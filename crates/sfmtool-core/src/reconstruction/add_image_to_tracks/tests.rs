// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tests for [`add_image_to_tracks`] on a synthetic capture: pinhole cameras
//! looking at a textured plane, points on the plane observed at their exact
//! projections, and one image that observes none of them.

use nalgebra::{Point3, Quaternion, UnitQuaternion, Vector3};
use ndarray::Array2;

use super::*;
use crate::camera::image::{Gamma, ImageU8, ImageU8Pyramid};
use crate::camera::{CameraIntrinsics, CameraModel, TiledPhotograph};
use crate::reconstruction::data::{Point3D, SfmrImage};

const IMG: u32 = 128;
const FOCAL: f64 = 160.0;
const PLANE_Z: f64 = 4.0;
const HALF_EXTENT: f64 = 0.12;
/// Camera centres. Images 0-3 observe the points; image 4 is the one added.
const CENTERS: [[f64; 3]; 5] = [
    [-0.5, -0.3, 0.0],
    [0.45, 0.25, 0.0],
    [0.1, -0.55, 0.0],
    [-0.35, 0.4, 0.0],
    [0.05, 0.1, 0.0],
];
const TARGET: usize = 4;

/// An accepted candidate for point `p`, at `(1, 1)` with a score of `0.9` and
/// nothing read.
fn accepted(p: u32) -> Accepted {
    Accepted {
        point: p,
        keypoint: [1.0, 1.0],
        zncc: 0.9,
        reading: ObservationReading::NOT_MEASURED,
        reading_options: None,
    }
}

fn pinhole() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: FOCAL,
            focal_length_y: FOCAL,
            principal_point_x: f64::from(IMG) / 2.0,
            principal_point_y: f64::from(IMG) / 2.0,
        },
        width: IMG,
        height: IMG,
        rolling_shutter: None,
    }
}

fn texture(x: f64, y: f64) -> f64 {
    127.5 + 55.0 * (x * 17.0).sin() + 45.0 * (y * 23.0).cos() + 25.0 * ((x + y) * 31.0).sin()
}

/// A texture unrelated to [`texture`], for a photograph of something else.
fn other_texture(x: f64, y: f64) -> f64 {
    // Blocks of hashed grey: uncorrelated with anything smooth.
    let (i, j) = ((x * 60.0).floor(), (y * 60.0).floor());
    let h = ((i * 12.9898 + j * 78.233).sin() * 43758.5453)
        .fract()
        .abs();
    40.0 + 175.0 * h
}

/// A camera at `center` looking down world `+z` (a half-turn about `x`).
fn down_z(center: [f64; 3]) -> (UnitQuaternion<f64>, Vector3<f64>) {
    (
        UnitQuaternion::from_quaternion(Quaternion::new(0.0, 1.0, 0.0, 0.0)),
        Vector3::new(-center[0], center[1], center[2]),
    )
}

/// What `camera` at `(q, t)` sees of the plane `z = PLANE_Z` painted with `tex`.
fn render(
    camera: &CameraIntrinsics,
    q: &UnitQuaternion<f64>,
    t: &Vector3<f64>,
    tex: fn(f64, f64) -> f64,
) -> ImageU8 {
    let pose = RigidTransform::from_wxyz_translation([q.w, q.i, q.j, q.k], [t.x, t.y, t.z]);
    let c = pose.inverse_translation_origin();
    let rinv = pose.rotation.inverse();
    let mut data = Vec::with_capacity((IMG * IMG) as usize);
    for row in 0..IMG {
        for col in 0..IMG {
            let ray = camera
                .pixel_to_ray(f64::from(col) + 0.5, f64::from(row) + 0.5)
                .unwrap();
            let d = rinv.rotate_vector(&Vector3::new(ray[0], ray[1], ray[2]));
            let lambda = (PLANE_Z - c.z) / d.z;
            let x = c.x + lambda * d.x;
            let y = c.y + lambda * d.y;
            data.push(tex(x, y).clamp(0.0, 255.0).round() as u8);
        }
    }
    ImageU8::new(IMG, IMG, 1, data).unwrap()
}

/// Every tile of `pyramid`, held as the tiled photograph a kernel reads.
fn in_memory(pyramid: ImageU8Pyramid) -> TiledPhotograph {
    TiledPhotograph::cut(&pyramid, crate::camera::PHOTOGRAPH_TILE_SIZE)
}

struct Capture {
    recon: SfmrReconstruction,
    photographs: Vec<TiledPhotograph>,
}

impl Capture {
    fn photographs(&self) -> Vec<Option<&TiledPhotograph>> {
        self.photographs.iter().map(Some).collect()
    }

    /// Where `world` lands in image `i`.
    fn project(&self, i: usize, world: Point3<f64>) -> [f64; 2] {
        let im = &self.recon.image_set.images[i];
        let q = im.quaternion_wxyz;
        let t = im.translation_xyz;
        let pose = RigidTransform::from_wxyz_translation([q.w, q.i, q.j, q.k], [t.x, t.y, t.z]);
        let cam = pose.transform_point(&world);
        let (u, v) = pinhole().ray_to_pixel([cam.x, cam.y, cam.z]).unwrap();
        [u, v]
    }

    /// Replace image `i`'s pose and photograph.
    fn repose(
        &mut self,
        i: usize,
        q: UnitQuaternion<f64>,
        t: Vector3<f64>,
        tex: fn(f64, f64) -> f64,
    ) {
        self.recon.image_set.images[i].quaternion_wxyz = q;
        self.recon.image_set.images[i].translation_xyz = t;
        self.photographs[i] = in_memory(
            ImageU8Pyramid::build(&render(&pinhole(), &q, &t, tex), 4, Gamma::SRGB).unwrap(),
        );
    }
}

/// Points on the plane at `points`, each observed by the images listed beside
/// it at its exact projections, over the five cameras of [`CENTERS`].
fn capture(points: &[(Point3<f64>, &[u32])]) -> Capture {
    let mut recon = SfmrReconstruction::demo(1);
    let n = CENTERS.len();
    recon.image_set.cameras = vec![pinhole()];
    recon.image_set.images = CENTERS
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let (q, t) = down_z(c);
            SfmrImage {
                name: format!("image_{i}.jpg"),
                camera_index: 0,
                quaternion_wxyz: q,
                translation_xyz: t,
                intrinsic_adjustment: Default::default(),
                readings: None,
            }
        })
        .collect();
    let stats_row = recon.image_set.depth_statistics.images[0].clone();
    recon.image_set.depth_statistics.images.resize(n, stats_row);
    let histogram_row = recon.image_set.depth_histogram_counts[0].clone();
    recon
        .image_set
        .depth_histogram_counts
        .resize(n, histogram_row);

    let photographs: Vec<TiledPhotograph> = CENTERS
        .iter()
        .map(|&c| {
            let (q, t) = down_z(c);
            in_memory(
                ImageU8Pyramid::build(&render(&pinhole(), &q, &t, texture), 4, Gamma::SRGB)
                    .unwrap(),
            )
        })
        .collect();
    let mut cap = Capture { recon, photographs };

    let mut tracks = Vec::new();
    let mut counts = Vec::new();
    let mut kps = Vec::new();
    let mut us = Vec::new();
    let mut vs = Vec::new();
    for (p, (world, observing)) in points.iter().enumerate() {
        counts.push(observing.len() as u32);
        for &image in observing.iter() {
            tracks.push(TrackObservation {
                image_index: image,
                point_index: p as u32,
            });
            let xy = cap.project(image as usize, *world);
            kps.push(xy[0] as f32);
            kps.push(xy[1] as f32);
        }
        us.extend_from_slice(&[HALF_EXTENT as f32, 0.0, 0.0]);
        // `u × v` is `-z`: the patch faces the cameras, as its normal says,
        // so the reference-view rule has candidates.
        vs.extend_from_slice(&[0.0, -HALF_EXTENT as f32, 0.0]);
    }
    let set = &mut cap.recon.point_set;
    set.points = points
        .iter()
        .map(|(world, _)| Point3D {
            position: *world,
            w: 1.0,
            color: [120, 130, 140],
            rms_reprojection_error: 0.5,
            normal: Vector3::new(0.0, 0.0, -1.0),
        })
        .collect();
    let m = tracks.len();
    set.tracks = tracks;
    set.observation_counts = counts;
    set.keypoints_xy = Some(Array2::from_shape_vec((m, 2), kps).unwrap());
    set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[0u8; 16]; n],
    };
    set.patch_u_halfvec_xyz = Some(Array2::from_shape_vec((points.len(), 3), us).unwrap());
    set.patch_v_halfvec_xyz = Some(Array2::from_shape_vec((points.len(), 3), vs).unwrap());
    cap.recon.metadata.feature_source =
        sfmtool_sfmr_format::FEATURE_SOURCE_EMBEDDED_PATCHES.to_string();
    cap.recon.rebuild_derived_fields();
    cap
}

const FOUR: &[u32] = &[0, 1, 2, 3];

fn grid_points() -> Vec<Point3<f64>> {
    let mut out = Vec::new();
    for iy in -1..=1 {
        for ix in -1..=1 {
            out.push(Point3::new(
                0.25 * f64::from(ix),
                0.25 * f64::from(iy),
                PLANE_Z,
            ));
        }
    }
    out
}

/// The fixed-bar rule: on a noiseless capture every reference agrees with
/// every other to the fifth decimal, so a bar drawn from them sits where
/// rounding decides, and the tests of everything but the rule use a fixed one.
/// The default options with the member self-similarity gate off. The plane's
/// texture renders smooth on the patch grid at this capture's scale, so about
/// half its cores read a radius over the default bar; these tests are about the
/// search and the rules, and
/// `the_self_similarity_gate_refuses_what_is_over_its_bar` covers the gate.
fn gate_off() -> AddImageToTracksOptions {
    let mut options = AddImageToTracksOptions::default();
    options.localize.max_member_zncc_self_similarity_radius = 0.0;
    options
}

fn fixed() -> AddImageToTracksOptions {
    AddImageToTracksOptions {
        rule: AcceptRule::FixedZncc,
        min_zncc: 0.9,
        ..gate_off()
    }
}

fn run(
    cap: &Capture,
    options: &AddImageToTracksOptions,
) -> (SfmrReconstruction, AddImageToTracksReport) {
    add_image_to_tracks(
        &cap.recon,
        TARGET,
        &cap.photographs(),
        crate::camera::sampler::test_pool(),
        options,
        &Progress::none(),
    )
    .unwrap()
}

#[test]
fn the_default_self_similarity_gate_refuses_exactly_the_cores_over_its_bar() {
    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let cap = capture(&points);
    let (_, open) = run(&cap, &fixed());
    let gated_options = AddImageToTracksOptions {
        rule: AcceptRule::FixedZncc,
        min_zncc: 0.9,
        ..AddImageToTracksOptions::default()
    };
    let bar = gated_options
        .localize
        .max_member_zncc_self_similarity_radius;
    assert_eq!(bar, 2.5);
    let (_, gated) = run(&cap, &gated_options);
    let mut refused = 0;
    for (o, g) in open.candidates.iter().zip(&gated.candidates) {
        assert!(o.zncc_self_similarity_radius.is_finite());
        assert_eq!(o.zncc_self_similarity_radius, g.zncc_self_similarity_radius);
        if o.zncc_self_similarity_radius > bar {
            assert_eq!(g.refusal, Some(Refusal::Unlocalizable));
            refused += 1;
        } else {
            assert_eq!(g.refusal, o.refusal);
        }
    }
    assert!(refused > 0, "the scene has cores over the bar");
    assert!(refused < points.len(), "and cores under it");
}

#[test]
fn a_removed_observation_is_found_again_where_it_was() {
    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let cap = capture(&points);
    let (next, report) = run(&cap, &fixed());

    assert_eq!(report.candidates.len(), points.len());
    assert_eq!(
        report.accepted,
        points.len(),
        "{:?}",
        report.refusal_counts()
    );
    assert_eq!(
        report.observations_after,
        report.observations_before + points.len()
    );
    let kps = next.keypoints_xy().unwrap();
    for (p, (world, _)) in points.iter().enumerate() {
        let obs = next.observations_for_point(p).unwrap();
        let images: Vec<u32> = obs.iter().map(|o| o.image_index).collect();
        assert_eq!(images, vec![0, 1, 2, 3, 4], "tracks stay in image order");
        let row = next.point_set.observation_offsets[p] + 4;
        let expected = cap.project(TARGET, *world);
        let err =
            (f64::from(kps[[row, 0]]) - expected[0]).hypot(f64::from(kps[[row, 1]]) - expected[1]);
        assert!(
            err < 0.1,
            "point {p}: keypoint {err} px from its projection"
        );
        let c = &report.candidates[p];
        assert!(c.zncc > 0.95, "point {p}: zncc {}", c.zncc);
        assert_eq!(c.references, vec![0, 1, 2, 3]);
    }
}

#[test]
fn the_existing_observations_and_points_come_back_unchanged() {
    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let cap = capture(&points);
    let (next, _) = run(&cap, &fixed());
    let before = cap.recon.keypoints_xy().unwrap();
    let after = next.keypoints_xy().unwrap();
    // Every point gained an observation, so its error is scored again over
    // the whole track; everything else about it is unchanged.
    let mut rescored = next.clone();
    rescored.recompute_point_errors().unwrap();
    for p in 0..points.len() {
        let (got, was) = (&next.point_set.points[p], &cap.recon.point_set.points[p]);
        assert_eq!(
            (got.position, got.w, got.color, got.normal),
            (was.position, was.w, was.color, was.normal)
        );
        assert_ne!(got.rms_reprojection_error, was.rms_reprojection_error);
        assert_eq!(
            got.rms_reprojection_error,
            rescored.point_set.points[p].rms_reprojection_error
        );
        for k in 0..4 {
            let old = cap.recon.point_set.observation_offsets[p] + k;
            let new = next.point_set.observation_offsets[p] + k;
            assert_eq!(before.row(old), after.row(new));
        }
    }
    assert_eq!(
        next.point_set.patch_u_halfvec_xyz,
        cap.recon.point_set.patch_u_halfvec_xyz
    );
    assert_eq!(
        next.metadata.observation_count as usize,
        next.point_set.tracks.len()
    );
}

#[test]
fn a_two_observation_track_is_judged_by_the_pair_rule() {
    let cap = capture(&[(Point3::new(0.1, -0.05, PLANE_Z), &[1, 3])]);
    let (_, report) = run(
        &cap,
        &AddImageToTracksOptions {
            rule: AcceptRule::TrackBasis {
                statistic: BasisStatistic::Min,
                pair: PairRule {
                    statistic: PairStatistic::Mean,
                    factor: 0.95,
                },
            },
            ..gate_off()
        },
    );
    let c = &report.candidates[0];
    assert_eq!(c.references.len(), 2);
    assert_eq!(c.pair_zncc.len(), 2);
    assert!(c.bar.is_finite() && c.judged.is_finite());
    assert_eq!(c.refusal, None, "judged {} against bar {}", c.judged, c.bar);
}

#[test]
fn a_photograph_of_something_else_is_refused_photometrically() {
    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let mut cap = capture(&points);
    let (q, t) = down_z(CENTERS[TARGET]);
    cap.repose(TARGET, q, t, other_texture);
    for rule in [
        AcceptRule::FixedZncc,
        AddImageToTracksOptions::default().rule,
        AcceptRule::PooledBasis {
            statistic: BasisStatistic::Min,
        },
    ] {
        let options = AddImageToTracksOptions {
            rule,
            min_zncc: 0.7,
            ..fixed()
        };
        let (next, report) = run(&cap, &options);
        assert_eq!(
            report.accepted,
            0,
            "{rule:?}: {:?}",
            report.refusal_counts()
        );
        assert_eq!(
            next.point_set.tracks.len(),
            cap.recon.point_set.tracks.len()
        );
    }
}

#[test]
fn a_point_outside_the_frame_is_not_in_frame() {
    let cap = capture(&[(Point3::new(3.0, 0.0, PLANE_Z), &[0, 1])]);
    let (_, report) = run(&cap, &fixed());
    assert_eq!(report.candidates[0].refusal, Some(Refusal::NotInFrame));
}

#[test]
fn a_camera_behind_the_plane_is_back_facing() {
    let points: Vec<(Point3<f64>, &[u32])> = vec![(Point3::new(0.0, 0.0, PLANE_Z), FOUR)];
    let mut cap = capture(&points);
    // Looking down world -z from beyond the plane: the identity rotation puts
    // the camera's forward axis along -z.
    let q = UnitQuaternion::identity();
    let t = -Vector3::new(0.05, 0.1, 8.0);
    cap.repose(TARGET, q, t, texture);
    let (_, report) = run(&cap, &fixed());
    assert_eq!(report.candidates[0].refusal, Some(Refusal::BackFacing));
    let options = AddImageToTracksOptions {
        require_facing: false,
        ..fixed()
    };
    let (_, report) = run(&cap, &options);
    assert_ne!(report.candidates[0].refusal, Some(Refusal::BackFacing));
}

#[test]
fn two_points_at_one_place_keep_one_observation() {
    let world = Point3::new(0.0, 0.0, PLANE_Z);
    let cap = capture(&[(world, FOUR), (world, FOUR)]);
    let (_, report) = run(&cap, &fixed());
    assert_eq!(report.accepted, 1);
    let shared = report
        .candidates
        .iter()
        .filter(|c| c.refusal == Some(Refusal::SharedKeypoint))
        .count();
    assert_eq!(shared, 1);
}

/// Of two candidates either side of a panorama's seam, a fraction of a pixel
/// apart, the one with the higher score is kept; on a lens they are a width
/// apart, and both are.
#[test]
fn two_candidates_across_a_panorama_s_seam_keep_one_observation() {
    let mut recon = capture(&[(Point3::new(0.0, 0.0, PLANE_Z), FOUR)]).recon;
    let mut refused = |model: Option<CameraModel>| {
        if let Some(model) = model {
            for camera in &mut recon.image_set.cameras {
                camera.model = model.clone();
            }
        }
        let mut candidates: Vec<CandidateReport> =
            [([0.2, 64.0], 0.8), ([f64::from(IMG) - 0.2, 64.0], 0.9)]
                .into_iter()
                .enumerate()
                .map(|(i, (keypoint, zncc))| CandidateReport {
                    keypoint: Some(keypoint),
                    zncc,
                    ..CandidateReport::new(i as u32)
                })
                .collect();
        let none = Array2::zeros((recon.point_set.tracks.len(), 2));
        separate(&recon, TARGET, &none, &mut candidates, &fixed());
        candidates.iter().map(|c| c.refusal).collect::<Vec<_>>()
    };
    assert_eq!(refused(None), [None, None]);
    assert_eq!(
        refused(Some(CameraModel::Equirectangular)),
        [Some(Refusal::SharedKeypoint), None]
    );
}

#[test]
fn a_score_is_stored_on_the_confidence_byte_scale() {
    // A measured score is never the `0` that means unmeasured; a score that
    // is not a number is unmeasured.
    assert_eq!(observation_confidence_byte(1.0), 255);
    assert_eq!(observation_confidence_byte(0.5), 128);
    assert_eq!(observation_confidence_byte(0.0), 1);
    assert_eq!(observation_confidence_byte(-0.4), 1);
    assert_eq!(observation_confidence_byte(1.7), 255);
    assert_eq!(observation_confidence_byte(f64::NAN), 0);
    assert_eq!(observation_confidence_byte(f64::INFINITY), 0);
}

#[test]
fn the_confidence_column_is_extended_in_lockstep() {
    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let mut cap = capture(&points);
    cap.recon.point_set.observation_confidence = Some(vec![200; cap.recon.point_set.tracks.len()]);
    let (next, report) = run(&cap, &fixed());
    let conf = next.point_set.observation_confidence.as_ref().unwrap();
    assert_eq!(conf.len(), next.point_set.tracks.len());
    for (p, c) in report.candidates.iter().enumerate() {
        let start = next.point_set.observation_offsets[p];
        assert_eq!(&conf[start..start + 4], &[200; 4]);
        assert_eq!(conf[start + 4], observation_confidence_byte(c.zncc));
        assert!(conf[start + 4] >= 1);
    }
}

#[test]
fn the_new_views_readings_are_written_with_its_observation() {
    // The base has no readings, so the column is created: every existing row
    // is not measured, and each added observation carries the readings of its
    // tile at the keypoint written, with the score it was judged on where the
    // template is the stored bitmap.
    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let cap = capture(&points);
    let (next, report) = run(&cap, &fixed());
    let rows = &next
        .point_set
        .observation_readings
        .as_ref()
        .expect("a measured row adds the column")
        .rows;
    assert_eq!(rows.len(), next.point_set.tracks.len());
    let mut added = 0;
    for (p, c) in report.candidates.iter().enumerate() {
        let start = next.point_set.observation_offsets[p];
        assert!(rows[start..start + 4].iter().all(|r| !r.is_measured()));
        if c.refusal.is_some() {
            continue;
        }
        added += 1;
        let row = rows[start + 4];
        assert_eq!(row, c.reading);
        assert!(row.is_measured());
        assert!(row.zoom[0] > 0.0 && row.cos_view_angle > 0.0);
        let z = row.blur_matched_bitmap_zncc;
        assert!(z.is_nan() || z == c.zncc as f32, "{z} against {}", c.zncc);
    }
    assert!(added > 0);
}

#[test]
fn the_new_rows_stand_under_the_options_they_were_read_with() {
    // A base without readings takes the options the new views were read
    // under; a base whose readings stand under another resolution keeps its
    // own, and the new rows are not measured rather than mixed in.
    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let cap = capture(&points);
    let (next, report) = run(&cap, &fixed());
    let options = next
        .point_set
        .observation_readings
        .as_ref()
        .expect("created")
        .options;
    let read = report
        .candidates
        .iter()
        .find_map(|c| c.reading_options)
        .expect("a candidate was read");
    assert_eq!(options, read);
    assert_eq!(
        options.sampler,
        crate::reconstruction::ReadingSampler::PerView
    );

    let mut cap = capture(&points);
    let mut other = read;
    other.resolution += 8;
    cap.recon.point_set.observation_readings = Some(ObservationReadings::not_measured(
        cap.recon.point_set.tracks.len(),
        other,
    ));
    let (next, _report) = run(&cap, &fixed());
    let readings = next.point_set.observation_readings.as_ref().expect("kept");
    assert_eq!(readings.options, other);
    assert!(readings.rows.iter().all(|r| !r.is_measured()));
}

#[test]
fn a_position_gate_refuses_what_lands_too_far() {
    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let cap = capture(&points);
    let options = AddImageToTracksOptions {
        position_gate: PositionGate::MaxPx(-1.0),
        ..fixed()
    };
    let (_, report) = run(&cap, &options);
    assert_eq!(report.accepted, 0);
    assert!(report
        .candidates
        .iter()
        .all(|c| c.refusal == Some(Refusal::TooFar)));
}

#[test]
fn the_calls_preconditions_are_refused_by_name() {
    let cap = capture(&[(Point3::new(0.0, 0.0, PLANE_Z), FOUR)]);
    let options = fixed();
    let photos = cap.photographs();
    assert!(matches!(
        add_image_to_tracks(
            &cap.recon,
            9,
            &photos,
            crate::camera::sampler::test_pool(),
            &options,
            &Progress::none()
        ),
        Err(AddImageToTracksError::NoSuchImage { .. })
    ));
    let mut missing = photos.clone();
    missing[TARGET] = None;
    assert!(matches!(
        add_image_to_tracks(
            &cap.recon,
            TARGET,
            &missing,
            crate::camera::sampler::test_pool(),
            &options,
            &Progress::none()
        ),
        Err(AddImageToTracksError::NoTargetImage(TARGET))
    ));
    let mut unposed = cap.recon.clone();
    unposed.image_set.images[TARGET].translation_xyz = Vector3::new(f64::NAN, 0.0, 0.0);
    assert!(matches!(
        add_image_to_tracks(
            &unposed,
            TARGET,
            &photos,
            crate::camera::sampler::test_pool(),
            &options,
            &Progress::none()
        ),
        Err(AddImageToTracksError::Unposed(TARGET))
    ));
    // An embedded_patches value whose keypoint column a caller took out has
    // no pixel to start any observation from.
    let mut no_keypoints = cap.recon.clone();
    no_keypoints.point_set.keypoints_xy = None;
    assert_eq!(
        add_image_to_tracks(
            &no_keypoints,
            TARGET,
            &photos,
            crate::camera::sampler::test_pool(),
            &options,
            &Progress::none()
        )
        .err(),
        Some(AddImageToTracksError::NoKeypoints)
    );
}

#[test]
fn a_missing_reference_image_leaves_that_reference_out() {
    let points: Vec<(Point3<f64>, &[u32])> = vec![(Point3::new(0.0, 0.0, PLANE_Z), FOUR)];
    let cap = capture(&points);
    let mut photos = cap.photographs();
    photos[0] = None;
    photos[1] = None;
    let (_, report) = add_image_to_tracks(
        &cap.recon,
        TARGET,
        &photos,
        crate::camera::sampler::test_pool(),
        &fixed(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(report.candidates[0].references, vec![2, 3]);
    photos[2] = None;
    let (_, report) = add_image_to_tracks(
        &cap.recon,
        TARGET,
        &photos,
        crate::camera::sampler::test_pool(),
        &fixed(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(
        report.candidates[0].refusal,
        Some(Refusal::TooFewReferences)
    );
}

#[test]
fn basis_statistics_read_as_documented() {
    let v = [0.9, 0.8, 0.7, 0.95, 0.85];
    assert_eq!(BasisStatistic::Min.bar(&v), 0.7);
    assert!((BasisStatistic::FractionOfMedian { fraction: 0.5 }.bar(&v) - 0.425).abs() < 1e-12);
    let mad = BasisStatistic::MedianMinusMad { k: 1.0 }.bar(&v);
    assert!((mad - (0.85 - MAD_TO_SIGMA * 0.05)).abs() < 1e-12);
    assert!(BasisStatistic::Min.bar(&[]).is_nan());
}

/// The poses of the capture's images, for building [`ProjectedImage`]s.
fn poses_of(cap: &Capture) -> Vec<RigidTransform> {
    cap.recon
        .image_set
        .images
        .iter()
        .map(|im| {
            let (q, t) = (im.quaternion_wxyz, im.translation_xyz);
            RigidTransform::from_wxyz_translation([q.w, q.i, q.j, q.k], [t.x, t.y, t.z])
        })
        .collect()
}

/// Point `world`'s patch as [`capture`] frames it.
fn patch_at(world: Point3<f64>) -> OrientedPatch {
    let mut patch = OrientedPatch::new(world, Vector3::x(), -Vector3::y(), [HALF_EXTENT; 2]);
    patch.w = 1.0;
    patch
}

/// A stored bitmap column for `points`, each its reference view's tile among
/// its observing views at the projections of its position moved by `shift`,
/// on a 24 px grid.
fn stored_bitmaps(
    cap: &Capture,
    points: &[(Point3<f64>, &[u32])],
    shift: Vector3<f64>,
) -> ndarray::Array4<u8> {
    use crate::patch::stored_bitmap::render_patch_bitmap;
    let r = 24usize;
    let poses = poses_of(cap);
    let camera = pinhole();
    let views: Vec<ProjectedImage<'_>> = (0..CENTERS.len())
        .map(|i| ProjectedImage {
            camera: &camera,
            cam_from_world: &poses[i],
            source: &cap.photographs[i],
        })
        .collect();
    let mut column = ndarray::Array4::<u8>::zeros((points.len(), r, r, 4));
    for (p, (world, observing)) in points.iter().enumerate() {
        let kps: Vec<[f64; 2]> = observing
            .iter()
            .map(|&i| cap.project(i as usize, world + shift))
            .collect();
        let params = KeypointSubpixelParams {
            resolution: r as u32,
            ..KeypointSubpixelParams::default()
        };
        let bitmap = render_patch_bitmap(
            &patch_at(*world),
            &views,
            crate::camera::sampler::test_pool(),
            observing,
            &kps,
            |_| None,
            &params,
            &Progress::none(),
        )
        .unwrap()
        .unwrap();
        column
            .index_axis_mut(ndarray::Axis(0), p)
            .as_slice_mut()
            .unwrap()
            .copy_from_slice(&bitmap.rgba);
    }
    column
}

#[test]
fn a_stored_bitmap_template_finds_the_same_keypoint() {
    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let mut cap = capture(&points);
    let column = stored_bitmaps(&cap, &points, Vector3::zeros());
    cap.recon.point_set.patch_bitmaps_y_x_rgba = Some(std::sync::Arc::new(column));
    let options = AddImageToTracksOptions {
        template: TemplateSource::StoredBitmap,
        subpixel: false,
        ..fixed()
    };
    let (_, report) = run(&cap, &options);
    assert_eq!(
        report.accepted,
        points.len(),
        "{:?}",
        report.refusal_counts()
    );
    for (p, (world, _)) in points.iter().enumerate() {
        let c = &report.candidates[p];
        assert_eq!(c.template, Some(TemplateKind::StoredBitmap));
        let expected = cap.project(TARGET, *world);
        let kp = c.keypoint.unwrap();
        let err = (kp[0] - expected[0]).hypot(kp[1] - expected[1]);
        assert!(err < 0.25, "point {p}: {err} px");
        assert!(c.zncc > 0.95, "point {p}: zncc {}", c.zncc);
    }
}

/// The template is the stored bitmap where the value stores one: a bitmap
/// rendered a little way along the plane from the point puts the new keypoint
/// at that place, where a template rendered from the observations would put it
/// at the point's projection.
#[test]
fn the_template_is_the_stored_bitmap_where_there_is_one() {
    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let mut cap = capture(&points);
    // Four grid px along the patch's u axis.
    let shift = Vector3::new(0.04, 0.0, 0.0);
    let column = stored_bitmaps(&cap, &points, shift);
    cap.recon.point_set.patch_bitmaps_y_x_rgba = Some(std::sync::Arc::new(column));
    for (template, moved) in [
        (TemplateSource::StoredBitmap, shift),
        (TemplateSource::Rendered, Vector3::zeros()),
    ] {
        let options = AddImageToTracksOptions {
            template,
            position_gate: PositionGate::Off,
            ..fixed()
        };
        let (_, report) = run(&cap, &options);
        assert_eq!(
            report.accepted,
            points.len(),
            "{template:?}: {:?}",
            report.refusal_counts()
        );
        for (p, (world, _)) in points.iter().enumerate() {
            let c = &report.candidates[p];
            let expected_kind = match template {
                TemplateSource::StoredBitmap => TemplateKind::StoredBitmap,
                TemplateSource::Rendered => TemplateKind::ReferenceObservation,
            };
            assert_eq!(c.template, Some(expected_kind));
            let expected = cap.project(TARGET, world + moved);
            let kp = c.keypoint.unwrap();
            let err = (kp[0] - expected[0]).hypot(kp[1] - expected[1]);
            assert!(err < 0.25, "{template:?} point {p}: {err} px");
        }
    }
}

/// Searched against the rendered template, an added observation of a point
/// with a stored bitmap is still read against that bitmap: its row is the one
/// a writer of the column reads, its tile rendered on the bitmap's grid at the
/// keypoint written and scored against the stored bitmap, whether or not the
/// localizer's grid is the bitmap's. A point whose bitmap row is all zero has
/// no stored bitmap, so its row has `NaN` scores.
#[test]
fn rendered_template_rows_are_scored_against_the_stored_bitmap() {
    use crate::patch::observation_reading::read_view_tile;
    use crate::patch::reference_view::render_view_tile;
    use crate::patch::stored_bitmap::{stored_bitmap_planes, BitmapScorer};

    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let mut cap = capture(&points);
    let mut column = stored_bitmaps(&cap, &points, Vector3::zeros());
    let bitmap_r = column.shape()[1];
    let zeroed = points.len() / 2;
    column.index_axis_mut(ndarray::Axis(0), zeroed).fill(0);
    cap.recon.point_set.patch_bitmaps_y_x_rgba = Some(std::sync::Arc::new(column.clone()));
    let poses = poses_of(&cap);
    let camera = pinhole();
    let target = ProjectedImage {
        camera: &camera,
        cam_from_world: &poses[TARGET],
        source: &cap.photographs[TARGET],
    };
    for resolution in [bitmap_r as u32, 16] {
        let mut options = AddImageToTracksOptions {
            position_gate: PositionGate::Off,
            ..fixed()
        };
        options.localize.resolution = resolution;
        assert_eq!(options.template, TemplateSource::Rendered);
        let (next, report) = run(&cap, &options);
        let readings = next
            .point_set
            .observation_readings
            .as_ref()
            .expect("a measured row adds the column");
        assert_eq!(readings.options.resolution as usize, bitmap_r);
        let mut added = 0;
        for (p, (world, _)) in points.iter().enumerate() {
            let c = &report.candidates[p];
            if c.refusal.is_some() {
                continue;
            }
            added += 1;
            assert_eq!(c.template, Some(TemplateKind::ReferenceObservation));
            let row = readings.rows[next.point_set.observation_offsets[p] + 4];
            assert_eq!(row, c.reading);
            if p == zeroed {
                assert!(
                    row.is_measured()
                        && row.plain_bitmap_zncc.is_nan()
                        && row.blur_matched_bitmap_zncc.is_nan(),
                    "resolution {resolution} zeroed point {p}: {row:?}"
                );
                continue;
            }
            assert!(
                row.plain_bitmap_zncc.is_finite() && row.blur_matched_bitmap_zncc.is_finite(),
                "resolution {resolution} point {p}: {row:?}"
            );
            let planes = stored_bitmap_planes(column.index_axis(ndarray::Axis(0), p)).unwrap();
            let mut scorer = BitmapScorer::new(&planes, options.localize.window);
            let tile = render_view_tile(
                &patch_at(*world),
                &target,
                &mut crate::camera::sampler::test_regions(target.source),
                c.keypoint,
                bitmap_r,
                options.localize.sampler,
                &Progress::none(),
            )
            .unwrap();
            // The capture's patch is exact where the call's is read from the
            // `f32` half-vectors, so the two agree to a few `f32` ulps.
            let expected = read_view_tile(&tile, Some(&mut scorer), false).unwrap();
            let close = |a: f32, b: f32| (a - b).abs() <= 1e-5 * b.abs().max(1.0);
            let pairs = [
                (row.plain_bitmap_zncc, expected.plain_bitmap_zncc),
                (
                    row.blur_matched_bitmap_zncc,
                    expected.blur_matched_bitmap_zncc,
                ),
                (row.ellipse_axes[0], expected.ellipse_axes[0]),
                (row.ellipse_axes[1], expected.ellipse_axes[1]),
                (row.cos_view_angle, expected.cos_view_angle),
                (row.zoom[0], expected.zoom[0]),
                (row.zoom[1], expected.zoom[1]),
            ];
            assert!(
                pairs.iter().all(|&(a, b)| close(a, b)),
                "resolution {resolution} point {p}: {row:?} against {expected:?}"
            );
        }
        assert!(
            added > 0 && report.candidates[zeroed].refusal.is_none(),
            "resolution {resolution}: {:?}",
            report.refusal_counts()
        );
    }
}

/// Without bitmaps, the template is the point's stored reference observation
/// rendered at its keypoint: moving that keypoint moves where the new view is
/// placed by as much, the reference reads `1.0`, and neither its keypoint nor
/// the point's reference index is changed by the new observation.
#[test]
fn without_bitmaps_the_stored_reference_observation_is_the_template() {
    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let mut cap = capture(&points);
    // Image 1's observation (index 1 in each track) is the reference, its
    // keypoint one source px to the right of the projection. The cameras are
    // parallel at one depth, so one px there is one px in the target.
    let n = points.len();
    cap.recon.point_set.reference_observations = Some(vec![1; n]);
    let Some(keypoints_xy) = cap.recon.point_set.keypoints_xy.as_mut() else {
        unreachable!()
    };
    for p in 0..n {
        let row = cap.recon.point_set.observation_offsets[p] + 1;
        keypoints_xy[[row, 0]] += 1.0;
    }
    let before = cap.recon.keypoints_xy().unwrap().clone();
    let options = AddImageToTracksOptions {
        position_gate: PositionGate::Off,
        ..fixed()
    };
    let (next, report) = run(&cap, &options);
    assert_eq!(report.accepted, n, "{:?}", report.refusal_counts());
    let after = next.keypoints_xy().unwrap();
    for (p, (world, _)) in points.iter().enumerate() {
        let c = &report.candidates[p];
        assert_eq!(c.template, Some(TemplateKind::ReferenceObservation));
        assert_eq!(c.reference_observation, Some(1));
        assert_eq!(c.references[1], 1);
        assert_eq!(c.reference_zncc[1], 1.0);
        let proj = cap.project(TARGET, *world);
        let kp = c.keypoint.unwrap();
        let err = (kp[0] - (proj[0] + 1.0)).hypot(kp[1] - proj[1]);
        assert!(err < 0.25, "point {p}: {err} px from the moved place");
        // The reference's keypoint, and every other, is as it was.
        for k in 0..4 {
            let old = cap.recon.point_set.observation_offsets[p] + k;
            let new = next.point_set.observation_offsets[p] + k;
            assert_eq!(before.row(old), after.row(new));
        }
    }
    // Image 4 lands after image 1 in every track, so the index stands.
    assert_eq!(next.point_set.reference_observations, Some(vec![1; n]));
}

/// Without a stored reference observation (no column, or `-1`), the
/// reference-view rule picks one from the existing observations' renders at
/// their keypoints, and its render is the template.
#[test]
fn without_a_stored_reference_the_rule_picks_one() {
    use crate::patch::reference_view::ReferenceViewOptions;
    use crate::patch::stored_bitmap::render_reference;
    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let mut cap = capture(&points);
    let options = fixed();
    let poses = poses_of(&cap);
    let camera = pinhole();
    let picks: Vec<Option<usize>> = {
        let views: Vec<ProjectedImage<'_>> = (0..CENTERS.len())
            .map(|i| ProjectedImage {
                camera: &camera,
                cam_from_world: &poses[i],
                source: &cap.photographs[i],
            })
            .collect();
        points
            .iter()
            .map(|(world, observing)| {
                let kps: Vec<Option<[f64; 2]>> = observing
                    .iter()
                    .map(|&i| Some(cap.project(i as usize, *world)))
                    .collect();
                let render = render_reference(
                    &patch_at(*world),
                    &views,
                    &mut (observing)
                        .iter()
                        .map(|&v| {
                            (
                                v,
                                crate::camera::sampler::test_regions((&views)[v as usize].source),
                            )
                        })
                        .collect::<Vec<_>>(),
                    &kps,
                    |_| None,
                    options.localize.resolution,
                    options.localize.sampler,
                    &ReferenceViewOptions::default(),
                    &Progress::none(),
                )
                .unwrap();
                render.reading.choice.reference
            })
            .collect()
    };
    assert!(
        picks.iter().all(Option::is_some),
        "the rule picks a view: {picks:?}"
    );
    for column in [None, Some(vec![-1; points.len()])] {
        cap.recon.point_set.reference_observations = column.clone();
        let (next, report) = run(&cap, &options);
        assert_eq!(report.accepted, points.len());
        for (p, c) in report.candidates.iter().enumerate() {
            assert_eq!(c.template, Some(TemplateKind::ReferenceObservation));
            assert_eq!(c.reference_observation, picks[p], "point {p}");
            assert_eq!(c.reference_zncc[picks[p].unwrap()], 1.0);
        }
        // The pick is not written as the point's reference observation.
        assert_eq!(next.point_set.reference_observations, column);
    }
}

/// Where every reference sees the patch from behind its frame, every view is
/// back-facing and the rule finds no eligible view; with no stored bitmap or
/// reference observation to use instead there is no template, and no point is
/// extended.
#[test]
fn where_every_reference_sees_the_patch_from_behind_no_point_is_extended() {
    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let mut cap = capture(&points);
    let n = points.len();
    let v = Array2::from_shape_fn(
        (n, 3),
        |(_, k)| if k == 1 { HALF_EXTENT as f32 } else { 0.0 },
    );
    cap.recon.point_set.patch_v_halfvec_xyz = Some(v);
    let (out, report) = run(&cap, &fixed());
    assert_eq!(report.accepted, 0);
    assert_eq!(Refusal::NoReferenceView.name(), "no_reference_view");
    for c in &report.candidates {
        assert_eq!(c.refusal, Some(Refusal::NoReferenceView));
        assert_eq!(c.template, None);
    }
    assert_eq!(
        out.point_set.observation_counts,
        cap.recon.point_set.observation_counts
    );
}

/// A texture fine enough that the references' renders carry detail on the
/// patch grid, for a stored bitmap sharper than an out-of-focus view.
fn fine_texture(x: f64, y: f64) -> f64 {
    127.5 + 50.0 * (x * 90.0).sin() + 40.0 * (y * 75.0).cos() + 30.0 * ((x - y) * 60.0).sin()
}

/// [`fine_texture`] as an out-of-focus photograph shows it: every sinusoid
/// attenuated, the finest most.
fn blurred_fine_texture(x: f64, y: f64) -> f64 {
    127.5
        + 50.0 * 0.15 * (x * 90.0).sin()
        + 40.0 * 0.25 * (y * 75.0).cos()
        + 30.0 * 0.4 * ((x - y) * 60.0).sin()
}

/// The new view's score, the one the bars judge and the confidence column
/// stores, is its blur-matched score against the template, read as the bench
/// reads a row against the stored bitmap, both where the template is the
/// reference observation's render and where it is the stored bitmap. The
/// references see a fine texture and the new view an out-of-focus copy of it,
/// so the template is blurred for some candidates and their score is not the
/// plain one.
#[test]
fn the_new_views_score_is_blur_matched_against_the_template() {
    use crate::patch::reference_view::render_view_tile;
    use crate::patch::stored_bitmap::{bitmap_from_tile, bitmap_planes, BitmapScorer};

    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let mut cap = capture(&points);
    let n = points.len();
    for (i, &center) in CENTERS.iter().enumerate() {
        let (q, t) = down_z(center);
        let tex = if i == TARGET {
            blurred_fine_texture
        } else {
            fine_texture
        };
        cap.repose(i, q, t, tex);
    }
    cap.recon.point_set.reference_observations = Some(vec![2; n]);
    cap.recon.point_set.observation_confidence = Some(vec![200; cap.recon.point_set.tracks.len()]);
    let column = stored_bitmaps(&cap, &points, Vector3::zeros());
    cap.recon.point_set.patch_bitmaps_y_x_rgba = Some(std::sync::Arc::new(column.clone()));
    let poses = poses_of(&cap);
    let camera = pinhole();
    let view = |i: usize| ProjectedImage {
        camera: &camera,
        cam_from_world: &poses[i],
        source: &cap.photographs[i],
    };
    for template in [TemplateSource::Rendered, TemplateSource::StoredBitmap] {
        let options = AddImageToTracksOptions {
            rule: AcceptRule::FixedZncc,
            min_zncc: -2.0,
            position_gate: PositionGate::Off,
            template,
            ..gate_off()
        };
        let (next, report) = run(&cap, &options);
        let r = options.localize.resolution as usize;
        let sampler = options.localize.sampler;
        let (mut scored, mut blurred) = (0, 0);
        let conf = next.point_set.observation_confidence.as_ref().unwrap();
        for (p, (world, _)) in points.iter().enumerate() {
            let c = &report.candidates[p];
            let Some(kp) = c.keypoint else { continue };
            if c.refusal.is_some() {
                continue;
            }
            let patch = patch_at(*world);
            let bitmap = match template {
                TemplateSource::Rendered => bitmap_from_tile(
                    &render_view_tile(
                        &patch,
                        &view(2),
                        &mut crate::camera::sampler::test_regions(view(2).source),
                        Some(cap.project(2, *world)),
                        r,
                        sampler,
                        &Progress::none(),
                    )
                    .unwrap(),
                ),
                TemplateSource::StoredBitmap => {
                    assert_eq!(c.template, Some(TemplateKind::StoredBitmap));
                    column
                        .index_axis(ndarray::Axis(0), p)
                        .as_slice()
                        .unwrap()
                        .to_vec()
                }
            };
            let planes = bitmap_planes(&bitmap, r).unwrap();
            let mut scorer = BitmapScorer::new(&planes, options.localize.window);
            let tile = render_view_tile(
                &patch,
                &view(TARGET),
                &mut crate::camera::sampler::test_regions(view(TARGET).source),
                Some(kp),
                r,
                sampler,
                &Progress::none(),
            )
            .unwrap();
            let score = scorer.score(&tile.planes(), None).unwrap();
            assert_eq!(c.zncc, score.blur_matched_zncc, "{template:?} point {p}");
            scored += 1;
            if score.blur_sigma > 0.0 && score.blur_matched_zncc != score.plain_zncc {
                blurred += 1;
            }
            let start = next.point_set.observation_offsets[p];
            assert_eq!(
                conf[start + 4],
                observation_confidence_byte(c.zncc),
                "{template:?} point {p}"
            );
        }
        assert!(
            scored > n / 2,
            "{template:?}: {scored} of {n} candidates scored"
        );
        assert!(
            blurred > 0,
            "{template:?}: the template was blurred for no candidate"
        );
    }
}

/// A candidate refused before its new view was scored carries no reference
/// scores, so the report holds blur-matched scores only; a scored one carries
/// one per reference.
#[test]
fn a_candidate_refused_before_scoring_carries_no_reference_scores() {
    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let cap = capture(&points);
    // The default member gate refuses about half the cores as unlocalizable.
    let options = AddImageToTracksOptions {
        rule: AcceptRule::FixedZncc,
        min_zncc: -2.0,
        ..AddImageToTracksOptions::default()
    };
    let (_, report) = run(&cap, &options);
    let mut refused = 0;
    for c in &report.candidates {
        match c.refusal {
            Some(Refusal::Unlocalizable | Refusal::NoPeak | Refusal::PeakAtEdge) => {
                refused += 1;
                assert!(c.reference_zncc.is_empty(), "{:?}", c.refusal);
            }
            None => assert_eq!(c.reference_zncc.len(), c.references.len()),
            _ => {}
        }
    }
    assert!(refused > 0, "{:?}", report.refusal_counts());
}

/// A new view whose tile could not be read against the template (a `NaN`
/// score) is refused as unscorable, not left for the rule to refuse as below
/// its floor or bar.
#[test]
fn a_nan_score_is_unscorable() {
    let mut c = CandidateReport::new(0);
    settle_score(&mut c, vec![1.0, 0.8], f64::NAN);
    assert_eq!(c.refusal, Some(Refusal::Unscorable));
    let mut c = CandidateReport::new(0);
    settle_score(&mut c, vec![1.0, 0.8], 0.2);
    assert_eq!(c.refusal, None);
    assert_eq!(c.zncc, 0.2);
    assert_eq!(c.reference_zncc, vec![1.0, 0.8]);
}

/// The bars read the existing observations' blur-matched scores against the
/// template, the reference observation's left out.
#[test]
fn the_bars_read_the_references_scores_against_the_template() {
    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let mut cap = capture(&points);
    cap.recon.point_set.reference_observations = Some(vec![2; points.len()]);
    // Pooled: the bar is the smallest score of any reference but the
    // reference observation, over the candidates that reached the verdict.
    let pooled = AddImageToTracksOptions {
        rule: AcceptRule::PooledBasis {
            statistic: BasisStatistic::Min,
        },
        min_zncc: 0.0,
        ..gate_off()
    };
    let (_, report) = run(&cap, &pooled);
    let mut want = f64::INFINITY;
    for c in &report.candidates {
        assert_eq!(c.reference_observation, Some(2));
        assert_eq!(c.reference_zncc.len(), 4);
        assert_eq!(c.reference_zncc[2], 1.0);
        let scores: Vec<f64> = c.bar_zncc().collect();
        assert_eq!(scores.len(), 3);
        // The views see the same synthetic texture, so each score is 1 up to
        // the rounding of a dot product of two `f32` unit vectors, which can
        // land just above 1 (it does on the non-AVX2 render path).
        assert!(
            scores.iter().all(|&z| z <= 1.0 + 1e-6 && z > 0.5),
            "{scores:?}"
        );
        want = scores.iter().copied().fold(want, f64::min);
    }
    assert_eq!(report.pooled_bar, Some(want));
    // A track's own: the statistic over its three other references' scores.
    let track = AddImageToTracksOptions {
        rule: AcceptRule::TrackBasis {
            statistic: BasisStatistic::FractionOfMedian { fraction: 0.9 },
            pair: PairRule {
                statistic: PairStatistic::Mean,
                factor: 0.9,
            },
        },
        min_zncc: 0.0,
        ..gate_off()
    };
    let (_, report) = run(&cap, &track);
    for c in &report.candidates {
        let scores: Vec<f64> = c.bar_zncc().collect();
        let want = BasisStatistic::FractionOfMedian { fraction: 0.9 }.bar(&scores);
        assert_eq!(c.bar, want);
    }
    // And on a hand-built candidate: a reference observation's `1.0` would
    // raise the median from 0.62 to 0.63.
    let mut c = CandidateReport::new(0);
    c.references = vec![0, 1, 2, 3];
    c.reference_observation = Some(0);
    c.reference_zncc = vec![1.0, 0.6, 0.62, 0.64];
    c.zncc = 0.58;
    judge(&mut c, &track, None);
    assert!((c.bar - 0.9 * 0.62).abs() < 1e-12, "{}", c.bar);
}

#[test]
fn pooled_or_track_accepts_what_either_bar_accepts() {
    let options = AddImageToTracksOptions::default();
    let mut c = CandidateReport::new(0);
    c.references = vec![0, 1, 2];
    c.reference_zncc = vec![0.6, 0.62, 0.64];
    // Below the pooled bar, above 0.9 of its own track's median.
    c.zncc = 0.58;
    judge(&mut c, &options, Some(0.7));
    assert_eq!(c.refusal, None);
    assert!((c.bar - 0.9 * 0.62).abs() < 1e-12);
    // Below both.
    let mut c2 = c.clone();
    c2.refusal = None;
    c2.zncc = 0.5;
    c2.reference_zncc = vec![0.8, 0.85, 0.9];
    judge(&mut c2, &options, Some(0.7));
    assert_eq!(c2.refusal, Some(Refusal::BelowBar));
    // Above the pooled bar, whatever the track says.
    let mut c3 = c2.clone();
    c3.refusal = None;
    c3.zncc = 0.72;
    judge(&mut c3, &options, Some(0.7));
    assert_eq!(c3.refusal, None);
    assert_eq!(c3.bar, 0.7);
}

/// An observation added before a point's reference observation moves the
/// index down one place, so it still names the same observation; one added
/// after it leaves the index alone, and the bitmap is not re-rendered.
#[test]
fn an_added_observation_moves_the_reference_index_past_it() {
    let mut recon = SfmrReconstruction::demo(4);
    let m = recon.point_set.tracks.len();
    recon.point_set.keypoints_xy = Some(Array2::<f32>::zeros((m, 2)));
    recon.point_set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[0u8; 16]; recon.image_count()],
    };
    // The reference column is present with the patch frame, so the points
    // carry one.
    let n = recon.point_count();
    recon.point_set.patch_u_halfvec_xyz = Some(Array2::from_elem((n, 3), 0.5));
    recon.point_set.patch_v_halfvec_xyz = Some(Array2::from_elem((n, 3), 0.25));
    // Point 2 sees images 2 and 3; point 3 sees images 3 and 4.
    recon.point_set.reference_observations = Some(vec![-1, -1, 1, 0]);
    let image_of = |r: &SfmrReconstruction, p: usize| {
        r.point_set
            .reference_observation_row(p)
            .map(|row| r.point_set.tracks[row].image_index)
    };
    // Image 0 lands before both observations of points 2 and 3.
    let out = insert_observations(&recon, 0, &[accepted(2), accepted(3)]);
    assert_eq!(
        out.point_set.reference_observations,
        Some(vec![-1, -1, 2, 1])
    );
    assert_eq!(image_of(&out, 2), Some(3));
    assert_eq!(image_of(&out, 3), Some(3));
    // Image 7 lands after them.
    let out = insert_observations(&recon, 7, &[accepted(2)]);
    assert_eq!(
        out.point_set.reference_observations,
        Some(vec![-1, -1, 1, 0])
    );
    out.validate_point_columns().unwrap();
}

#[test]
fn the_default_pooled_bar_is_the_median_minus_two_scaled_deviations() {
    // Measured on the reference render, the bar at three deviations let
    // through more bad extra observations on kerry_park than at two; see the
    // spec's "How the bars were measured on the reference render".
    match AddImageToTracksOptions::default().rule {
        AcceptRule::PooledOrTrack { pooled, .. } => {
            assert_eq!(pooled, BasisStatistic::MedianMinusMad { k: 2.0 });
        }
        other => panic!("the default rule is PooledOrTrack, got {other:?}"),
    }
}

/// The added observations get the default row, every patch keeps its height
/// row, and every existing observation keeps its bits in its new place.
#[test]
fn an_added_observation_gets_the_default_visibility_row() {
    use crate::reconstruction::data::test_support::{
        assert_terms_kept_in_place, surface_rows, with_test_patch_surface,
        with_test_view_direction_terms,
    };
    let mut recon = SfmrReconstruction::demo(6);
    let m = recon.point_set.tracks.len();
    recon.point_set.keypoints_xy = Some(Array2::<f32>::zeros((m, 2)));
    recon.point_set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[0u8; 16]; recon.image_count()],
    };
    with_test_patch_surface(&mut recon, 4);
    let recon = with_test_view_direction_terms(&recon);
    // Image 0 lands before point 4's observations, image 7 after point 5's.
    let out = insert_observations(&recon, 0, &[accepted(4)]);
    let out = insert_observations(&out, 7, &[accepted(5)]);
    assert_terms_kept_in_place(&recon, &out);
    out.point_set.validate_patch_surface().unwrap();
    for p in 0..6 {
        let (heights, bits) = surface_rows(&recon.point_set, p);
        let (new_heights, new_bits) = surface_rows(&out.point_set, p);
        assert_eq!(new_heights, heights, "point {p}");
        let default = sfmtool_sfmr_format::default_visibility_row(&heights);
        let expected: Vec<Vec<u8>> = match p {
            4 => std::iter::once(default).chain(bits).collect(),
            5 => bits.into_iter().chain(std::iter::once(default)).collect(),
            _ => bits,
        };
        assert_eq!(new_bits, expected, "point {p}");
    }
}

/// A measured point's added observation, which gets the default visibility
/// row, is read on its tile through the point's surface over the included
/// texels, whichever template the search read; an unmeasured point's is read
/// on the flat tile, as without a surface.
#[test]
fn a_measured_points_added_row_is_read_through_its_surface() {
    use crate::patch::observation_reading::read_view_tile;
    use crate::patch::reference_view::render_view_tile;
    use crate::patch::stored_bitmap::{
        render_observation_tile, stored_bitmap_planes, BitmapScorer, BitmapSurface,
    };

    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let mut cap = capture(&points);
    let column = stored_bitmaps(&cap, &points, Vector3::zeros());
    let r = column.shape()[1];
    cap.recon.point_set.patch_bitmaps_y_x_rgba = Some(std::sync::Arc::new(column.clone()));
    let measured = 0;
    with_point_0_measured(&mut cap.recon.point_set, r);
    let set = &cap.recon.point_set;
    let surface = BitmapSurface::of_new_observation(set, measured).unwrap();
    assert_eq!(
        surface.visible.iter().filter(|&&v| !v).count(),
        16,
        "the default row sees every included texel"
    );
    assert!(BitmapSurface::of_new_observation(set, 1).is_none());

    let poses = poses_of(&cap);
    let camera = pinhole();
    let target = ProjectedImage {
        camera: &camera,
        cam_from_world: &poses[TARGET],
        source: &cap.photographs[TARGET],
    };
    for template in [TemplateSource::Rendered, TemplateSource::StoredBitmap] {
        let options = AddImageToTracksOptions {
            template,
            position_gate: PositionGate::Off,
            ..fixed()
        };
        let (next, report) = run(&cap, &options);
        let readings = next.point_set.observation_readings.as_ref().unwrap();
        for p in [measured, 1] {
            let c = &report.candidates[p];
            assert!(
                c.refusal.is_none(),
                "{template:?} point {p}: {:?}",
                c.refusal
            );
            let row = readings.rows[next.point_set.observation_offsets[p] + 4];
            let planes = stored_bitmap_planes(column.index_axis(ndarray::Axis(0), p)).unwrap();
            let mut scorer = BitmapScorer::new(&planes, options.localize.window);
            let mut regions = crate::camera::sampler::test_regions(target.source);
            let patch = patch_at(points[p].0);
            let (sampler, quiet) = (options.localize.sampler, Progress::none());
            let flat_tile = render_view_tile(
                &patch,
                &target,
                &mut regions,
                c.keypoint,
                r,
                sampler,
                &quiet,
            )
            .unwrap();
            let flat = read_view_tile(&flat_tile, Some(&mut scorer), false).unwrap();
            let expected = if p == measured {
                let tile = render_observation_tile(
                    &patch,
                    Some(&surface),
                    &target,
                    &mut regions,
                    c.keypoint,
                    r,
                    sampler,
                    &quiet,
                )
                .unwrap();
                assert_eq!(tile.valid.iter().filter(|&&v| !v).count(), 16);
                read_view_tile(&tile, Some(&mut scorer), false).unwrap()
            } else {
                flat
            };
            // The capture's patch is exact where the call's is read from the
            // `f32` half-vectors, so the two agree to a few `f32` ulps.
            let close = |a: f32, b: f32| (a - b).abs() <= 1e-5 * b.abs().max(1.0);
            let pairs = [
                (row.plain_bitmap_zncc, expected.plain_bitmap_zncc),
                (
                    row.blur_matched_bitmap_zncc,
                    expected.blur_matched_bitmap_zncc,
                ),
                (row.ellipse_axes[0], expected.ellipse_axes[0]),
                (row.zoom[0], expected.zoom[0]),
                (row.zoom[1], expected.zoom[1]),
            ];
            assert!(
                pairs.iter().all(|&(a, b)| close(a, b)),
                "{template:?} point {p}: {row:?} against {expected:?}"
            );
            if p == measured {
                assert!(!close(row.zoom[1], flat.zoom[1]), "{row:?} {flat:?}");
            }
        }
    }
}

/// The texels of the block [`with_point_0_measured`] leaves out of point 0's
/// patch, at row `y` and column `x` of a 24-texel grid.
fn in_hole(y: usize, x: usize) -> bool {
    (9..13).contains(&y) && (4..8).contains(&x)
}

/// Give every point of `set` a patch surface at resolution `r`, every one
/// unmeasured but point 0, measured on the plane `h = 0.1·s` with the block
/// [`in_hole`] left out.
fn with_point_0_measured(set: &mut crate::reconstruction::PointSet, r: usize) {
    use sfmtool_sfmr_format::{
        encode_patch_height, PatchSurfaceColumns, PatchSurfaceStatus, PATCH_HEIGHT_EXCLUDED,
    };
    let measured = 0;
    let has = vec![true; set.points.len()];
    let owners: Vec<u32> = set.tracks.iter().map(|t| t.point_index).collect();
    let mut columns = PatchSurfaceColumns::default_rows(r, &has, &owners).unwrap();
    columns.status[measured] = PatchSurfaceStatus::Measured.code();
    for y in 0..r {
        for x in 0..r {
            let s = (2 * x + 1) as f64 / r as f64 - 1.0;
            columns.height_codes_y_x[[measured, y, x]] = if in_hole(y, x) {
                PATCH_HEIGHT_EXCLUDED
            } else {
                encode_patch_height(0.1 * s).unwrap()
            };
        }
    }
    for j in set.observation_offsets[measured]..set.observation_offsets[measured + 1] {
        for i in (0..r * r).filter(|&i| in_hole(i / r, i % r)) {
            columns.visibility_y_x_bits[[j, i / 8]] &= !(1 << (i % 8));
        }
    }
    set.patch_surface = Some(std::sync::Arc::new(columns));
    set.validate_patch_surface().unwrap();
}

/// A copy of `cap`.
fn capture_clone(cap: &Capture) -> Capture {
    Capture {
        recon: cap.recon.clone(),
        photographs: cap.photographs.clone(),
    }
}

/// A measured point's new view is searched, refined and scored through its
/// surface, so its candidate is not what it is without the surface, while
/// every unmeasured point's candidate is, number for number, its reading
/// included, under either template.
#[test]
fn an_unmeasured_point_is_measured_as_without_patch_surfaces() {
    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let mut cap = capture(&points);
    let column = stored_bitmaps(&cap, &points, Vector3::zeros());
    cap.recon.point_set.patch_bitmaps_y_x_rgba = Some(std::sync::Arc::new(column.clone()));
    let flat = capture_clone(&cap);
    with_point_0_measured(&mut cap.recon.point_set, column.shape()[1]);
    for template in [TemplateSource::Rendered, TemplateSource::StoredBitmap] {
        let options = AddImageToTracksOptions {
            template,
            position_gate: PositionGate::Off,
            ..fixed()
        };
        let (_, through) = run(&cap, &options);
        let (_, plain) = run(&flat, &options);
        let (a, b) = (&through.candidates[0], &plain.candidates[0]);
        assert!(a.refusal.is_none() && b.refusal.is_none(), "{template:?}");
        assert_ne!(a.keypoint, b.keypoint, "{template:?}");
        assert_ne!(a.zncc, b.zncc, "{template:?}");
        for p in 1..points.len() {
            assert_eq!(
                through.candidates[p], plain.candidates[p],
                "{template:?} point {p}"
            );
        }
    }
}

/// A stored bitmap carries no colour at its texels with alpha `0`: whatever
/// their colour bytes hold, a point's new view is searched, refined, scored
/// and read the same as with those bytes `0`, for a measured point, whose
/// texels are excluded or included, for an unmeasured one, and in a
/// reconstruction with no patch surface.
#[test]
fn a_points_bitmap_texels_with_alpha_0_take_no_part() {
    let points: Vec<(Point3<f64>, &[u32])> = grid_points().into_iter().map(|p| (p, FOUR)).collect();
    let mut cap = capture(&points);
    let mut column = stored_bitmaps(&cap, &points, Vector3::zeros());
    let r = column.shape()[1];
    // The colourless texels: the hole, which point 0's surface leaves out,
    // and a block of included texels, as its reference would leave without
    // colour where it does not see them.
    let colourless =
        |y: usize, x: usize| in_hole(y, x) || ((14..18).contains(&y) && (14..18).contains(&x));
    for p in [0, 1] {
        for y in 0..r {
            for x in (0..r).filter(|&x| colourless(y, x)) {
                for c in 0..4 {
                    column[[p, y, x, c]] = 0;
                }
            }
        }
    }
    let mut painted = column.clone();
    for p in [0, 1] {
        for y in 0..r {
            for x in (0..r).filter(|&x| colourless(y, x)) {
                for c in 0..3 {
                    painted[[p, y, x, c]] = if (x + y + c).is_multiple_of(2) {
                        250
                    } else {
                        5
                    };
                }
            }
        }
    }
    let options = AddImageToTracksOptions {
        template: TemplateSource::StoredBitmap,
        position_gate: PositionGate::Off,
        ..fixed()
    };
    let compare = |cap: &mut Capture, label: &str| {
        cap.recon.point_set.patch_bitmaps_y_x_rgba = Some(std::sync::Arc::new(column.clone()));
        let (_, zeroed) = run(cap, &options);
        cap.recon.point_set.patch_bitmaps_y_x_rgba = Some(std::sync::Arc::new(painted.clone()));
        let (_, repainted) = run(cap, &options);
        for p in [0, 1] {
            let (a, b) = (&zeroed.candidates[p], &repainted.candidates[p]);
            assert!(a.refusal.is_none(), "{label} point {p}");
            assert_eq!(
                a.template,
                Some(TemplateKind::StoredBitmap),
                "{label} point {p}"
            );
            assert_eq!(a, b, "{label} point {p}");
        }
    };
    compare(&mut cap, "no patch surface");
    with_point_0_measured(&mut cap.recon.point_set, r);
    compare(&mut cap, "point 0 measured");
}
