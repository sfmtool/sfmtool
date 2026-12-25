// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use nalgebra::{Point3, Vector3};

use super::*;
use crate::camera::image::{Gamma, ImageU8, ImageU8Pyramid};
use crate::camera::{CameraIntrinsics, CameraModel, TiledPhotograph};
use crate::geometry::RigidTransform;
use crate::patch::blur_matched::test_tiles::{grained, textured};
use crate::patch::pair_sharpness::MAX_MATCHED_LENGTH;
use crate::patch::reference_view::{choose_reference_view, ReferenceExclusion};

fn window() -> PatchWindow {
    PatchWindow::GaussianDisk { sigma: 0.6 }
}

// ---- The scores --------------------------------------------------------------

/// A bitmap sharper than an observation along every direction is blurred to
/// the observation's sharpness, and only the bitmap: the blur-matched score
/// rises over the plain one, and the width is reported.
#[test]
fn a_sharp_bitmap_is_blurred_to_a_blurrier_observation() {
    let bitmap = textured(11, 0.8);
    let observation = bitmap.blurred(1.5, &mut BlurScratch::default());
    let untouched = observation.clone();
    let mut scorer = BitmapScorer::new(&bitmap, window());
    assert!(
        scorer.assessment().is_none(),
        "not read before it is needed"
    );
    let score = scorer.score(&observation, None).unwrap();
    assert!(score.blur_sigma > 0.0, "{score:?}");
    assert!(!score.sharper_than_bitmap);
    assert!(
        score.blur_matched_zncc > score.plain_zncc + 0.02,
        "blur-matched {} against plain {}",
        score.blur_matched_zncc,
        score.plain_zncc
    );
    // The middle and every ninth are read against the same blurred bitmap,
    // and rise with the whole tile.
    assert!(
        score.blur_matched_zncc_middle > score.plain_zncc_middle + 0.02,
        "{score:?}"
    );
    let cells = |grid: [[f64; 3]; 3]| grid.into_iter().flatten().collect::<Vec<_>>();
    let (plain, matched) = (
        cells(score.plain_zncc_grid),
        cells(score.blur_matched_zncc_grid),
    );
    assert!(
        plain.iter().zip(&matched).all(|(p, m)| m > p),
        "{plain:?} {matched:?}"
    );
    let blurred = bitmap.blurred(score.blur_sigma, &mut BlurScratch::default());
    let again = BitmapScorer::new(&blurred, window())
        .score(&observation, None)
        .unwrap();
    assert!((score.blur_matched_zncc_middle - again.plain_zncc_middle).abs() < 1e-9);
    assert_eq!(score.blur_matched_zncc_grid, again.plain_zncc_grid);
    assert!(scorer.assessment().is_some());
    // The observation's tile is read as it is.
    assert_eq!(observation, untouched);
    // The width aims at the observation's semi-minor axis, at most 2 grid px.
    let target = semi_axes(
        &read_tile_ellipse(
            &observation.values,
            observation.channels,
            observation.side,
            &observation.data,
        )
        .unwrap(),
    )[1]
    .min(MAX_MATCHED_LENGTH);
    let reached = scorer.assessment().unwrap().sigma_to_reach(target).unwrap();
    assert_eq!(score.blur_sigma, reached);
}

/// An observation sharper than the bitmap is read plain, neither tile
/// blurred, and is flagged as a candidate to replace the reference.
#[test]
fn an_observation_sharper_than_the_bitmap_is_read_plain() {
    let sharp = textured(12, 0.8);
    let bitmap = sharp.blurred(1.5, &mut BlurScratch::default());
    let mut scorer = BitmapScorer::new(&bitmap, window());
    let score = scorer.score(&sharp, None).unwrap();
    assert!(score.sharper_than_bitmap);
    assert_eq!(score.blur_sigma, 0.0);
    assert_read_plain(&score);
    assert!(scorer.assessment().is_none(), "no blur was needed");
}

/// Grain at another angle is not read as blur: neither tile is shorter than
/// the other along every direction, so the pair is read plain.
#[test]
fn grain_at_another_angle_is_read_plain() {
    let bitmap = grained(5, [0.0, 1.0]);
    let observation = grained(6, [1.0, 0.0]);
    let score = BitmapScorer::new(&bitmap, window())
        .score(&observation, None)
        .unwrap();
    assert_eq!(score.blur_sigma, 0.0);
    assert!(!score.sharper_than_bitmap);
    assert_read_plain(&score);
}

/// Every blur-matched reading of `score` is its plain one, bit for bit.
fn assert_read_plain(score: &BitmapScore) {
    assert_eq!(
        score.blur_matched_zncc.to_bits(),
        score.plain_zncc.to_bits()
    );
    assert_eq!(
        score.blur_matched_zncc_middle.to_bits(),
        score.plain_zncc_middle.to_bits()
    );
    let bits = |grid: [[f64; 3]; 3]| grid.map(|row| row.map(f64::to_bits));
    assert_eq!(
        bits(score.blur_matched_zncc_grid),
        bits(score.plain_zncc_grid)
    );
}

/// A pair whose sharpness differs by less than the ratio of 1.25 is read
/// plain.
#[test]
fn a_difference_under_the_ratio_is_read_plain() {
    let bitmap = textured(13, 1.0);
    let observation = bitmap.blurred(0.15, &mut BlurScratch::default());
    let e = |t: &TilePlanes| {
        semi_axes(&read_tile_ellipse(&t.values, t.channels, t.side, &t.data).unwrap())
    };
    let ([major, _], [_, minor]) = (e(&bitmap), e(&observation));
    assert!(minor < DEFAULT_MIN_ELLIPSE_RATIO * major, "{major} {minor}");
    let score = BitmapScorer::new(&bitmap, window())
        .score(&observation, None)
        .unwrap();
    assert_eq!(score.blur_sigma, 0.0);
    assert_read_plain(&score);
}

/// The reference observation is not scored, and every other observation is
/// scored as the scorer scores it alone; the assessment is read once however
/// many observations need it.
#[test]
fn the_reference_is_skipped_and_the_rest_scored_against_one_assessment() {
    let bitmap = textured(14, 0.8);
    let views: Vec<TilePlanes> = [0.0, 1.2, 1.4, 1.6]
        .iter()
        .map(|&s| bitmap.blurred(s, &mut BlurScratch::default()))
        .collect();
    let refs: Vec<&TilePlanes> = views.iter().collect();
    let scores = score_against_bitmap(&bitmap, &refs, &[None; 4], Some(0), window()).unwrap();
    assert!(scores[0].is_none());
    for (v, score) in scores.iter().enumerate().skip(1) {
        let alone = BitmapScorer::new(&bitmap, window())
            .score(&views[v], None)
            .unwrap();
        assert_eq!(score.unwrap(), alone, "view {v}");
        assert!(alone.blur_sigma > 0.0, "view {v}");
    }
    // Blurrier observations get the bitmap blurred further.
    let widths: Vec<f64> = scores[1..].iter().map(|s| s.unwrap().blur_sigma).collect();
    assert!(widths.windows(2).all(|w| w[0] <= w[1]), "{widths:?}");
}

/// A sample without data in either tile is left out of both scores.
#[test]
fn samples_without_data_are_left_out() {
    let bitmap = textured(15, 0.8);
    let mut holed = bitmap.clone();
    for k in 0..holed.side * 3 {
        holed.data[k] = false;
        for c in 0..3 {
            holed.values[c * holed.side * holed.side + k] = 0.0;
        }
    }
    let score = BitmapScorer::new(&bitmap, window())
        .score(&holed, None)
        .unwrap();
    assert!(
        (score.plain_zncc - 1.0).abs() < 1e-9,
        "{}",
        score.plain_zncc
    );
}

// ---- The bitmap --------------------------------------------------------------

fn pinhole() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: 200.0,
            focal_length_y: 200.0,
            principal_point_x: 64.0,
            principal_point_y: 64.0,
        },
        width: 128,
        height: 128,
        rolling_shutter: None,
    }
}

/// A camera at `(x, 0, 0)` looking down world `+z`.
fn pose_at(x: f64) -> RigidTransform {
    RigidTransform::from_wxyz_translation([0.0, 1.0, 0.0, 0.0], [-x, 0.0, 0.0])
}

/// The photograph a camera at `(x, 0, 0)` takes of the plane `z = 4` painted
/// with `paint(X, Y)`.
fn photograph(x: f64, paint: impl Fn(f64, f64) -> f64) -> TiledPhotograph {
    let data: Vec<u8> = (0..128u32)
        .flat_map(|v| (0..128u32).map(move |u| (u, v)))
        .map(|(u, v)| {
            let wx = x + (f64::from(u) + 0.5 - 64.0) * 4.0 / 200.0;
            let wy = -(f64::from(v) + 0.5 - 64.0) * 4.0 / 200.0;
            paint(wx, wy).clamp(0.0, 255.0) as u8
        })
        .collect();
    TiledPhotograph::cut(
        &ImageU8Pyramid::build(&ImageU8::new(128, 128, 1, data).unwrap(), 4, Gamma::SRGB).unwrap(),
        crate::camera::PHOTOGRAPH_TILE_SIZE,
    )
}

/// Fine and coarse sinusoids on the plane; `fine` scales the fine ones, so a
/// photograph painted with less of them reads blurrier.
fn paint(fine: f64) -> impl Fn(f64, f64) -> f64 {
    move |x, y| {
        128.0
            + 40.0 * (7.0 * x + 3.0 * y).sin()
            + 30.0 * (-4.0 * x + 9.0 * y + 1.0).sin()
            + fine * 25.0 * (31.0 * x - 17.0 * y).sin()
            + fine * 20.0 * (23.0 * x + 29.0 * y + 2.0).sin()
    }
}

/// Three views of a patch on the plane, the first sharp and the others with
/// less fine detail, each keypoint where the patch centre projects.
struct Scene {
    camera: CameraIntrinsics,
    poses: Vec<RigidTransform>,
    sources: Vec<TiledPhotograph>,
}

impl Scene {
    fn new() -> Self {
        let xs = [0.0, 0.15, -0.15];
        let fine = [1.0, 0.3, 0.2];
        Self {
            camera: pinhole(),
            poses: xs.iter().map(|&x| pose_at(x)).collect(),
            sources: xs
                .iter()
                .zip(fine)
                .map(|(&x, f)| photograph(x, paint(f)))
                .collect(),
        }
    }

    fn views(&self) -> Vec<ProjectedImage<'_>> {
        self.poses
            .iter()
            .zip(&self.sources)
            .map(|(pose, source)| ProjectedImage {
                camera: &self.camera,
                cam_from_world: pose,
                source,
            })
            .collect()
    }

    /// Where the camera at index `i` sees the world point `(x, y, 4)`.
    fn keypoint(&self, i: usize, x: f64, y: f64) -> [f64; 2] {
        let cx = [0.0, 0.15, -0.15][i];
        [64.0 + (x - cx) * 200.0 / 4.0, 64.0 - y * 200.0 / 4.0]
    }
}

fn patch(normal: Vector3<f64>) -> OrientedPatch {
    OrientedPatch::from_center_normal(
        Point3::new(0.0, 0.0, 4.0),
        normal,
        Vector3::y(),
        [0.25, 0.25],
    )
}

/// The stored bitmap is the tile of the view the rule picks, rendered at that
/// view's keypoint, with alpha 255 on the samples that carry data.
#[test]
fn the_bitmap_is_the_picked_view_s_tile() {
    let scene = Scene::new();
    let views = scene.views();
    let patch = patch(-Vector3::z());
    let keypoints: Vec<[f64; 2]> = (0..3).map(|i| scene.keypoint(i, 0.0, 0.0)).collect();
    let params = KeypointSubpixelParams {
        resolution: 24,
        ..Default::default()
    };
    let render = render_reference(
        &patch,
        &views,
        &mut [0, 1, 2]
            .iter()
            .map(|&v| {
                (
                    v,
                    crate::camera::sampler::test_regions((&views)[v as usize].source),
                )
            })
            .collect::<Vec<_>>(),
        &keypoints.iter().map(|&k| Some(k)).collect::<Vec<_>>(),
        |_| None,
        24,
        params.sampler,
        &params.reference_view,
        &Progress::none(),
    )
    .unwrap();
    let picked = render.reading.choice.reference.expect("a view is picked");
    // The pick is the rule's on the readings taken.
    assert_eq!(
        choose_reference_view(&render.reading.readings, &params.reference_view).reference,
        Some(picked)
    );
    // The sharp view has the shortest radius and is the pick.
    assert_eq!(picked, 0, "{:?}", render.semi_axes);
    let bitmap = render_patch_bitmap(
        &patch,
        &views,
        crate::camera::sampler::test_pool(),
        &[0, 1, 2],
        &keypoints,
        |_| None,
        &params,
        &Progress::none(),
    )
    .unwrap()
    .expect("a bitmap");
    assert_eq!(bitmap.reference, picked);
    assert_eq!(bitmap.rgba, bitmap_from_tile(&render.tiles[picked]));
    let tile = &render.tiles[picked];
    for (k, pixel) in bitmap.rgba.as_chunks::<4>().0.iter().enumerate() {
        let (row, col) = (k / 24, k % 24);
        let grey = tile.samples[[row, col, 0]];
        assert_eq!(pixel[..3], [grey, grey, grey]);
        assert_eq!(pixel[3], if tile.valid[k] { 255 } else { 0 });
    }
}

/// Where every view sees the patch from behind, every view is back-facing and
/// none is eligible, so there is no bitmap.
#[test]
fn a_patch_seen_only_from_behind_has_no_bitmap() {
    let scene = Scene::new();
    let views = scene.views();
    let backwards = patch(Vector3::z());
    let keypoints: Vec<[f64; 2]> = (0..3).map(|i| scene.keypoint(i, 0.0, 0.0)).collect();
    let params = KeypointSubpixelParams {
        resolution: 24,
        ..Default::default()
    };
    let render = render_reference(
        &backwards,
        &views,
        &mut [0, 1, 2]
            .iter()
            .map(|&v| {
                (
                    v,
                    crate::camera::sampler::test_regions((&views)[v as usize].source),
                )
            })
            .collect::<Vec<_>>(),
        &keypoints.iter().map(|&k| Some(k)).collect::<Vec<_>>(),
        |_| None,
        24,
        params.sampler,
        &params.reference_view,
        &Progress::none(),
    )
    .unwrap();
    let choice = &render.reading.choice;
    assert_eq!(choice.reference, None, "{:?}", render.reading.readings);
    assert!(choice
        .costs
        .iter()
        .all(|c| *c == Err(ReferenceExclusion::BackFacing)));
    assert!(render_patch_bitmap(
        &backwards,
        &views,
        crate::camera::sampler::test_pool(),
        &[0, 1, 2],
        &keypoints,
        |_| None,
        &params,
        &Progress::none()
    )
    .unwrap()
    .is_none());
    // Fewer than two views render no bitmap at all.
    assert!(render_patch_bitmap(
        &patch(-Vector3::z()),
        &views,
        crate::camera::sampler::test_pool(),
        &[0],
        &keypoints[..1],
        |_| None,
        &params,
        &Progress::none()
    )
    .unwrap()
    .is_none());
}

/// A patch near the photographs' edge, at `x` on the plane, its tiles
/// rendered with the default options.
fn edge_render(scene: &Scene, x: f64) -> (OrientedPatch, Vec<[f64; 2]>, ReferenceRender) {
    let views = scene.views();
    let edge = OrientedPatch::from_center_normal(
        Point3::new(x, 0.0, 4.0),
        -Vector3::z(),
        Vector3::y(),
        [0.25, 0.25],
    );
    let keypoints: Vec<[f64; 2]> = (0..3).map(|i| scene.keypoint(i, x, 0.0)).collect();
    let render = render_reference(
        &edge,
        &views,
        &mut [0, 1, 2]
            .iter()
            .map(|&v| {
                (
                    v,
                    crate::camera::sampler::test_regions((&views)[v as usize].source),
                )
            })
            .collect::<Vec<_>>(),
        &keypoints.iter().map(|&k| Some(k)).collect::<Vec<_>>(),
        |_| None,
        24,
        KeypointSubpixelParams::default().sampler,
        &ReferenceViewOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    (edge, keypoints, render)
}

/// A patch every view cuts with its photograph's border, the best view
/// covering between the floor of 0.9 and 0.99 of its tile: that view is
/// picked, with its coverage penalty, and stored and named.
#[test]
fn a_view_between_the_coverage_floor_and_full_coverage_is_stored() {
    let scene = Scene::new();
    let views = scene.views();
    let params = KeypointSubpixelParams {
        resolution: 24,
        ..Default::default()
    };
    let (edge, keypoints, render) = edge_render(&scene, -1.2);
    let readings = &render.reading.readings;
    let picked = render.reading.choice.reference.expect("a view is picked");
    let coverage = readings[picked].coverage.unwrap();
    assert!((0.9..0.99).contains(&coverage), "{readings:?}");
    let cost = render.reading.choice.costs[picked].unwrap();
    assert!(cost.coverage > 1.0, "{cost:?}");
    let bitmap = render_patch_bitmap(
        &edge,
        &views,
        crate::camera::sampler::test_pool(),
        &[0, 1, 2],
        &keypoints,
        |_| None,
        &params,
        &Progress::none(),
    )
    .unwrap()
    .expect("the pick's tile");
    assert_eq!(bitmap.reference, picked);
    assert_eq!(bitmap.rgba, bitmap_from_tile(&render.tiles[picked]));
}

/// A patch no view covers to the floor of 0.9: the rule picks nothing, so
/// there is no bitmap.
#[test]
fn a_patch_no_view_covers_to_the_floor_has_no_pick() {
    let scene = Scene::new();
    let views = scene.views();
    let params = KeypointSubpixelParams {
        resolution: 24,
        ..Default::default()
    };
    let (edge, keypoints, render) = edge_render(&scene, -1.3);
    let choice = &render.reading.choice;
    assert_eq!(choice.reference, None, "{:?}", render.reading.readings);
    assert_eq!(choice.costs.len(), 3);
    assert!(choice
        .costs
        .iter()
        .all(|c| *c == Err(ReferenceExclusion::Coverage)));
    assert!(render_patch_bitmap(
        &edge,
        &views,
        crate::camera::sampler::test_pool(),
        &[0, 1, 2],
        &keypoints,
        |_| None,
        &params,
        &Progress::none()
    )
    .unwrap()
    .is_none());
}

/// A patch larger than the photographs' frame and turned 45° in its plane,
/// so that in every view its four corners fall off the photograph while the
/// middle of its tile stays on it: no view reaches the coverage floor of 0.9,
/// so the rule picks nothing and there is no bitmap.
#[test]
fn with_no_eligible_view_there_is_no_bitmap() {
    let scene = Scene::new();
    let views = scene.views();
    let params = KeypointSubpixelParams {
        resolution: 24,
        ..Default::default()
    };
    let diamond = OrientedPatch::from_center_normal(
        Point3::new(0.0, 0.0, 4.0),
        -Vector3::z(),
        Vector3::new(1.0, 1.0, 0.0).normalize(),
        [1.17, 1.17],
    );
    let keypoints: Vec<[f64; 2]> = (0..3).map(|i| scene.keypoint(i, 0.0, 0.0)).collect();
    let render = render_reference(
        &diamond,
        &views,
        &mut [0, 1, 2]
            .iter()
            .map(|&v| {
                (
                    v,
                    crate::camera::sampler::test_regions((&views)[v as usize].source),
                )
            })
            .collect::<Vec<_>>(),
        &keypoints.iter().map(|&k| Some(k)).collect::<Vec<_>>(),
        |_| None,
        24,
        params.sampler,
        &params.reference_view,
        &Progress::none(),
    )
    .unwrap();
    let choice = &render.reading.choice;
    assert_eq!(choice.reference, None, "{:?}", render.reading.readings);
    assert_eq!(choice.costs.len(), 3);
    assert!(choice
        .costs
        .iter()
        .all(|c| *c == Err(ReferenceExclusion::Coverage)));
    assert!(render_patch_bitmap(
        &diamond,
        &views,
        crate::camera::sampler::test_pool(),
        &[0, 1, 2],
        &keypoints,
        |_| None,
        &params,
        &Progress::none()
    )
    .unwrap()
    .is_none());
}

/// `demo(points)` with inline keypoints, as an `embedded_patches` value holds
/// them.
fn demo_with_keypoints(points: usize) -> crate::SfmrReconstruction {
    let mut data = crate::SfmrReconstruction::demo(points).to_sfmr_data();
    let m = data.metadata.observation_count as usize;
    let n = data.metadata.image_count as usize;
    data.metadata.feature_source = sfmtool_sfmr_format::FEATURE_SOURCE_EMBEDDED_PATCHES.to_string();
    data.feature_indexes = None;
    data.feature_tool_hashes = None;
    data.sift_content_hashes = None;
    data.image_file_hashes = Some(vec![[7u8; 16]; n]);
    data.keypoints_xy = Some(ndarray::Array2::zeros((m, 2)));
    crate::SfmrReconstruction::from_sfmr_data(data).expect("the embedded demo loads")
}

/// Both whole-cloud renders refuse, before rendering anything, a
/// reconstruction without inline keypoints, a cloud whose patches do not all
/// name a point of it, and views that are not one per image.
#[test]
fn a_cloud_render_refuses_input_that_disagrees_with_the_reconstruction() {
    use crate::patch::observation_reading::read_cloud_observations;

    let recon = demo_with_keypoints(4);
    let points = recon.point_count();
    let images = recon.image_count();
    let cloud = |point_indexes: Vec<u32>| PatchCloud {
        patches: vec![patch(Vector3::z()); 2],
        point_indexes,
    };
    let render = |cloud: &PatchCloud, recon: &crate::SfmrReconstruction, views: usize| {
        let views: Vec<Option<ProjectedImage<'_>>> = vec![None; views];
        let bitmaps = render_patch_cloud_bitmaps(
            cloud,
            recon,
            &views,
            crate::camera::sampler::test_pool(),
            &KeypointSubpixelParams::default(),
            UnreferencedPoints::Pick,
            &Progress::none(),
        )
        .map(|_| ());
        let readings = read_cloud_observations(
            cloud,
            recon,
            &views,
            crate::camera::sampler::test_pool(),
            24,
            SamplerChoice::default(),
            &Progress::none(),
        )
        .map(|_| ());
        assert_eq!(bitmaps, readings, "the two renders check alike");
        bitmaps
    };

    assert_eq!(render(&cloud(vec![0, 1]), &recon, images), Ok(()));
    assert_eq!(
        render(
            &cloud(vec![0, 1]),
            &crate::SfmrReconstruction::demo_without_keypoints(4),
            images
        ),
        Err(CloudRenderError::NoInlineKeypoints)
    );
    assert_eq!(
        render(&cloud(vec![0]), &recon, images),
        Err(CloudRenderError::PointIndexes {
            patches: 2,
            point_indexes: 1
        })
    );
    assert_eq!(
        render(&cloud(vec![0, points as u32]), &recon, images),
        Err(CloudRenderError::PointOutOfRange {
            point_index: points as u32,
            points
        })
    );
    assert_eq!(
        render(&cloud(vec![0, 1]), &recon, images - 1),
        Err(CloudRenderError::ViewCount {
            views: images - 1,
            images
        })
    );
}

/// With `Pick`, a point at `-1` whose views to hand have photographs of
/// different channel counts is refused before anything is rendered, since the
/// rule compares its views; a point with a stored reference, a render that
/// skips the points at `-1`, and a point left with one view to hand render.
#[test]
fn a_cloud_render_refuses_a_point_to_pick_for_whose_views_differ_in_channel_count() {
    let recon = demo_with_keypoints(4);
    let points = recon.point_count();
    // Nothing is read: the refusal comes first, and every other render is
    // cancelled before its first patch, so any camera and poses serve.
    let camera = &pinhole();
    let poses: Vec<RigidTransform> = (0..recon.image_count())
        .map(|image| pose_at(image as f64))
        .collect();
    let tiled = |channels: u32| {
        TiledPhotograph::from_image(ImageU8::from_channels(8, 8, channels).unwrap(), Gamma::SRGB)
    };
    let (colour, grey) = (tiled(3), tiled(1));
    // Image 2 is grey, the rest colour. Point `i` is seen in images `i` and
    // `i + 1`, so points 1 and 2 have a grey and a colour view.
    let views: Vec<Option<ProjectedImage<'_>>> = poses
        .iter()
        .enumerate()
        .map(|(image, cam_from_world)| {
            Some(ProjectedImage {
                camera,
                cam_from_world,
                source: if image == 2 { &grey } else { &colour },
            })
        })
        .collect();
    let cloud = PatchCloud {
        patches: vec![patch(Vector3::z()); 3],
        point_indexes: vec![0, 2, 1],
    };
    let render = |recon: &crate::SfmrReconstruction,
                  views: &[Option<ProjectedImage<'_>>],
                  unreferenced: UnreferencedPoints,
                  progress: &Progress<'_>| {
        render_patch_cloud_bitmaps(
            &cloud,
            recon,
            views,
            crate::camera::sampler::test_pool(),
            &KeypointSubpixelParams::default(),
            unreferenced,
            progress,
        )
        .map(|_| ())
    };
    let refused = render(&recon, &views, UnreferencedPoints::Pick, &Progress::none());
    // The first point of the cloud's order that differs.
    assert_eq!(
        refused,
        Err(CloudRenderError::ChannelCounts {
            point_index: 2,
            image: 3,
            channels: 3,
            first_image: 2,
            first_channels: 1,
        })
    );
    assert!(
        refused.unwrap_err().to_string().contains("point 2"),
        "the message names the point"
    );

    // Cancelled, so a render that got past the check stops with the
    // cancellation.
    let stop = std::sync::atomic::AtomicBool::new(true);
    let cancelled = Progress::none().cancelled_by(&stop);
    let passes = Err(CloudRenderError::Cancelled);
    assert_eq!(
        render(&recon, &views, UnreferencedPoints::Skip, &cancelled),
        passes
    );
    let mut referenced = recon.clone();
    referenced.point_set.reference_observations = Some(vec![0; points]);
    assert_eq!(
        render(&referenced, &views, UnreferencedPoints::Pick, &cancelled),
        passes
    );
    let mut without_grey = views.clone();
    without_grey[2] = None;
    assert_eq!(
        render(&recon, &without_grey, UnreferencedPoints::Pick, &cancelled),
        passes
    );
}
