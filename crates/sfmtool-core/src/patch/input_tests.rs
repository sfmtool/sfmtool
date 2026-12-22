// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The patch kernels refuse caller input that does not fit together, before
//! reading anything: an image index past the views, keypoints or per-patch
//! lists that are not parallel to what they belong to, a matrix, bitmap or
//! tile of the wrong size, tiles that are not one shape, views whose
//! photographs differ in channel count where a kernel needs one count for
//! them all, and a search no machine can allocate buffers for.

use std::sync::atomic::AtomicBool;

use nalgebra::{Point3, Vector3};
use ndarray::Array3;

use crate::camera::image::{Gamma, ImageU8, ImageU8Pyramid};
use crate::camera::sampler::{test_pool, SamplerChoice, ViewRegions};
use crate::camera::{CameraIntrinsics, CameraModel, PhotographReadError, TiledPhotograph};
use crate::geometry::RigidTransform;
use crate::patch::cloud::OrientedPatch;
use crate::patch::keypoint_localize::{
    localize_patch_cloud_keypoints, localize_patch_keypoints, KeypointLocalizeParams,
    LocalizeError, NoTemplate, TrackReferences,
};
use crate::patch::keypoint_subpixel::{
    refine_patch_cloud_keypoints, refine_patch_keypoints, refine_view_against_reference,
    KeypointSubpixelParams, ReferenceTemplate,
};
use crate::patch::member_coherence::{
    member_zncc_matrix, validate_member_coherence, validate_patch_cloud_member_coherence,
    MemberCoherenceParams, MemberMatrix,
};
use crate::patch::normal_refine::PatchWindow;
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::observation_reading::read_view_tile;
use crate::patch::reference_view::{
    read_track, render_view_tile, ReferenceViewOptions, TileSemiAxes, ViewTile,
};
use crate::patch::spawn::{spawn_candidate_tracks, SpawnError, SpawnParams};
use crate::patch::stored_bitmap::{
    bitmap_from_tile, bitmap_planes, render_patch_bitmap, render_reference, score_against_bitmap,
    BitmapScorer,
};
use crate::patch::{PatchCloud, PatchInputError, PatchKernelError};
use crate::progress::Progress;

const R: u32 = 16;

fn camera() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: 300.0,
            focal_length_y: 300.0,
            principal_point_x: 160.0,
            principal_point_y: 120.0,
        },
        width: 320,
        height: 240,
        rolling_shutter: None,
    }
}

/// A textured photograph. What it shows does not matter to a refusal, only
/// that the views it backs are valid where the test means them to be.
fn photograph() -> TiledPhotograph {
    let (w, h) = (320u32, 240u32);
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let v = (x * 7 + y * 13) ^ (x * y);
            data.extend_from_slice(&[(v % 251) as u8, (v % 241) as u8, ((x + y) % 256) as u8]);
        }
    }
    let pyramid =
        ImageU8Pyramid::build(&ImageU8::new(w, h, 3, data).unwrap(), 3, Gamma::SRGB).unwrap();
    TiledPhotograph::cut(&pyramid, crate::camera::PHOTOGRAPH_TILE_SIZE)
}

/// A grey photograph the size of [`photograph`]'s.
fn grey_photograph() -> TiledPhotograph {
    let (w, h) = (320u32, 240u32);
    let data = (0..h)
        .flat_map(|y| (0..w).map(move |x| (((x * 7 + y * 13) ^ (x * y)) % 251) as u8))
        .collect();
    let pyramid =
        ImageU8Pyramid::build(&ImageU8::new(w, h, 1, data).unwrap(), 3, Gamma::SRGB).unwrap();
    TiledPhotograph::cut(&pyramid, crate::camera::PHOTOGRAPH_TILE_SIZE)
}

/// Three cameras along `x` looking down `-z`.
struct Scene {
    cameras: [CameraIntrinsics; 3],
    poses: Vec<RigidTransform>,
    source: TiledPhotograph,
}

impl Scene {
    fn new() -> Self {
        Self {
            cameras: [camera(), camera(), camera()],
            poses: [-0.2, 0.0, 0.2]
                .iter()
                .map(|&x| {
                    RigidTransform::from_wxyz_translation([1.0, 0.0, 0.0, 0.0], [-x, 0.0, 0.0])
                })
                .collect(),
            source: photograph(),
        }
    }

    fn views(&self) -> Vec<ProjectedImage<'_>> {
        self.cameras
            .iter()
            .zip(&self.poses)
            .map(|(camera, cam_from_world)| ProjectedImage {
                camera,
                cam_from_world,
                source: &self.source,
            })
            .collect()
    }
}

fn patch() -> OrientedPatch {
    OrientedPatch::from_center_normal(
        Point3::new(0.0, 0.0, -4.0),
        Vector3::z(),
        Vector3::y(),
        [0.1, 0.1],
    )
}

fn cloud(n: usize) -> PatchCloud {
    PatchCloud {
        patches: vec![patch(); n],
        point_indexes: (0..n as u32).collect(),
    }
}

fn view_out_of_range(argument: &str, view: u32) -> PatchInputError {
    PatchInputError::ViewOutOfRange {
        argument: argument.to_string(),
        view,
        views: 3,
    }
}

fn length(argument: &str, len: usize, parallel_to: &str, expected: usize) -> PatchInputError {
    PatchInputError::Length {
        argument: argument.to_string(),
        len,
        parallel_to: parallel_to.to_string(),
        expected,
    }
}

fn localize_params() -> KeypointLocalizeParams {
    KeypointLocalizeParams {
        resolution: R,
        ..KeypointLocalizeParams::default()
    }
}

fn refine_params() -> KeypointSubpixelParams {
    KeypointSubpixelParams {
        resolution: R,
        ..KeypointSubpixelParams::default()
    }
}

fn member_params() -> MemberCoherenceParams {
    MemberCoherenceParams {
        resolution: R,
        ..MemberCoherenceParams::default()
    }
}

const KP: Option<[f64; 2]> = Some([160.0, 120.0]);

#[test]
fn the_localizer_refuses_views_and_keypoints_that_do_not_fit() {
    let scene = Scene::new();
    let views = scene.views();
    let none = Progress::none();
    let one = |patch_views: &[u32], seeds: Option<&[Option<[f64; 2]>]>| {
        localize_patch_keypoints(
            &patch(),
            &views,
            test_pool(),
            patch_views,
            seeds,
            None,
            |_| None,
            &localize_params(),
            &none,
        )
        .expect_err("refused")
    };
    assert_eq!(
        one(&[0, 5], None),
        LocalizeError::Input(view_out_of_range("patch_views", 5))
    );
    assert_eq!(
        one(&[0, 1, 2], Some(&[KP][..])),
        LocalizeError::Input(length("patch_keypoints", 1, "patch_views", 3))
    );

    let cloud = cloud(2);
    let batch = |patch_views: &[Vec<u32>],
                 seeds: Option<&[Vec<Option<[f64; 2]>>]>,
                 references: Option<&[Option<usize>]>,
                 params: &KeypointLocalizeParams| {
        localize_patch_cloud_keypoints(
            &cloud,
            &views,
            test_pool(),
            patch_views,
            seeds,
            references,
            None,
            params,
            &none,
        )
    };
    let p = localize_params();
    let both = vec![vec![0, 1, 2]; 2];
    let refused = |r: Result<_, LocalizeError>| match r {
        Err(LocalizeError::Input(e)) => e,
        Err(e) => panic!("refused for another reason: {e}"),
        Ok(_) => panic!("not refused"),
    };
    let cloud_patches = "the cloud's patches";
    assert_eq!(
        refused(batch(&both[..1], None, None, &p)),
        length("patch_views", 1, cloud_patches, 2)
    );
    assert_eq!(
        refused(batch(&both, Some(&[vec![]][..]), None, &p)),
        length("patch_keypoints", 1, cloud_patches, 2)
    );
    assert_eq!(
        refused(batch(&both, None, Some(&[None; 3][..]), &p)),
        length("references", 3, cloud_patches, 2)
    );
    assert_eq!(
        refused(batch(&[vec![0], vec![1, 7]], None, None, &p)),
        view_out_of_range("patch_views[1]", 7)
    );
    assert_eq!(
        refused(batch(&both, Some(&[vec![KP; 2], vec![]][..]), None, &p)),
        length("patch_keypoints[0]", 2, "patch_views[0]", 3)
    );
    // A search no machine has the memory for is refused by the batch too,
    // where it used to panic.
    let wide = KeypointLocalizeParams {
        search: 1e7,
        ..localize_params()
    };
    assert!(
        matches!(
            batch(&both, None, None, &wide),
            Err(LocalizeError::OutOfMemory { .. })
        ),
        "a search past the machine's memory is refused"
    );
}

#[test]
fn the_track_references_refuse_views_and_keypoints_that_do_not_fit() {
    let scene = Scene::new();
    let views = scene.views();
    let build = |images: &[u32], keypoints: &[[f64; 2]]| {
        let mut references: Vec<(u32, ViewRegions<'_>)> = images
            .iter()
            .map(|&v| (v, ViewRegions::new(&scene.source, test_pool())))
            .collect();
        TrackReferences::build(
            &patch(),
            &views,
            &mut references,
            keypoints,
            None,
            None,
            |_| None,
            &localize_params(),
            &Progress::none(),
        )
        .err()
    };
    let kp = [160.0, 120.0];
    assert_eq!(
        build(&[0, 1], &[kp]),
        Some(PatchKernelError::Input(length(
            "keypoints",
            1,
            "references",
            2
        )))
    );
    assert_eq!(
        build(&[0, 3], &[kp, kp]),
        Some(PatchKernelError::Input(view_out_of_range("references", 3)))
    );
}

#[test]
fn the_sub_pixel_refiner_refuses_views_and_keypoints_that_do_not_fit() {
    let scene = Scene::new();
    let views = scene.views();
    let none = Progress::none();
    let one = |patch_views: &[u32], seeds: Option<&[Option<[f64; 2]>]>| {
        refine_patch_keypoints(
            &patch(),
            &views,
            test_pool(),
            patch_views,
            seeds,
            None,
            |_| None,
            &refine_params(),
            &none,
        )
        .expect_err("refused")
    };
    assert_eq!(
        one(&[4, 0], None),
        PatchKernelError::Input(view_out_of_range("patch_views", 4))
    );
    assert_eq!(
        one(&[0, 1], Some(&[KP, KP, KP][..])),
        PatchKernelError::Input(length("patch_keypoints", 3, "patch_views", 2))
    );

    let against = |target: u32, image: u32| {
        refine_view_against_reference(
            &patch(),
            &views,
            &mut ViewRegions::new(&scene.source, test_pool()),
            ReferenceTemplate::Observation {
                image,
                keypoint: [160.0, 120.0],
                surface: None,
            },
            target,
            [160.0, 120.0],
            None,
            &refine_params(),
            &none,
        )
        .err()
    };
    assert_eq!(
        against(3, 0),
        Some(PatchKernelError::Input(view_out_of_range("target", 3)))
    );
    assert_eq!(
        against(1, 9),
        Some(PatchKernelError::Input(view_out_of_range(
            "template's image",
            9
        )))
    );

    let cloud = cloud(2);
    let batch = |patch_views: &[Vec<u32>],
                 seeds: Option<&[Vec<Option<[f64; 2]>>]>,
                 references: Option<&[Option<usize>]>| {
        match refine_patch_cloud_keypoints(
            &cloud,
            &views,
            test_pool(),
            patch_views,
            seeds,
            references,
            None,
            &refine_params(),
            &none,
        ) {
            Err(PatchKernelError::Input(e)) => e,
            Err(e) => panic!("refused for another reason: {e}"),
            Ok(_) => panic!("not refused"),
        }
    };
    let both = vec![vec![0, 1, 2]; 2];
    let cloud_patches = "the cloud's patches";
    assert_eq!(
        batch(&both[..1], None, None),
        length("patch_views", 1, cloud_patches, 2)
    );
    assert_eq!(
        batch(&both, Some(&vec![vec![KP; 3]; 3][..]), None),
        length("patch_keypoints", 3, cloud_patches, 2)
    );
    assert_eq!(
        batch(&both, None, Some(&[None][..])),
        length("references", 1, cloud_patches, 2)
    );
    assert_eq!(
        batch(&[vec![3], vec![0]], None, None),
        view_out_of_range("patch_views[0]", 3)
    );
    assert_eq!(
        batch(&both, Some(&[vec![KP; 3], vec![]][..]), None),
        length("patch_keypoints[1]", 0, "patch_views[1]", 3)
    );
}

#[test]
fn member_coherence_refuses_views_keypoints_and_matrices_that_do_not_fit() {
    let scene = Scene::new();
    let views = scene.views();
    let none = Progress::none();
    let matrix = |members: &[u32], keypoints: Option<&[Option<[f64; 2]>]>| {
        let mut members: Vec<(u32, ViewRegions<'_>)> = members
            .iter()
            .map(|&v| (v, ViewRegions::new(&scene.source, test_pool())))
            .collect();
        member_zncc_matrix(
            &patch(),
            &views,
            &mut members,
            keypoints,
            |_| None,
            &member_params(),
            &none,
        )
        .expect_err("refused")
    };
    assert_eq!(
        matrix(&[0, 1, 6], None),
        PatchKernelError::Input(view_out_of_range("members", 6))
    );
    assert_eq!(
        matrix(&[0, 1, 2], Some(&[KP, KP][..])),
        PatchKernelError::Input(length("member_keypoints", 2, "members", 3))
    );

    let one = |members: &[u32], keypoints: Option<&[Option<[f64; 2]>]>| {
        validate_member_coherence(
            &patch(),
            &views,
            test_pool(),
            members,
            keypoints,
            &member_params(),
        )
        .expect_err("refused")
    };
    assert_eq!(
        one(&[8], None),
        PatchKernelError::Input(view_out_of_range("members", 8))
    );
    assert_eq!(
        one(&[0, 1], Some(&[KP][..])),
        PatchKernelError::Input(length("member_keypoints", 1, "members", 2))
    );

    let cloud = cloud(2);
    let batch = |patch_views: &[Vec<u32>], keypoints: Option<&[Vec<Option<[f64; 2]>>]>| {
        match validate_patch_cloud_member_coherence(
            &cloud,
            &views,
            test_pool(),
            patch_views,
            keypoints,
            &member_params(),
            &none,
        ) {
            Err(PatchKernelError::Input(e)) => e,
            Err(e) => panic!("refused for another reason: {e}"),
            Ok(_) => panic!("not refused"),
        }
    };
    let both = vec![vec![0, 1, 2]; 2];
    assert_eq!(
        batch(&both[..1], None),
        length("patch_views", 1, "the cloud's patches", 2)
    );
    assert_eq!(
        batch(&both, Some(&[vec![KP; 3]][..])),
        length("patch_keypoints", 1, "patch_views", 2)
    );
    assert_eq!(
        batch(&[vec![0, 1], vec![2, 3]], None),
        view_out_of_range("patch_views[1]", 3)
    );
    assert_eq!(
        batch(&both, Some(&[vec![KP; 3], vec![KP; 2]][..])),
        length("patch_keypoints[1]", 2, "patch_views[1]", 3)
    );

    // A matrix built from the caller's own tables.
    let size = |argument: &str, len| PatchInputError::MatrixSize {
        argument: argument.to_string(),
        len,
        members: 2,
    };
    let table = vec![1.0; 4];
    assert_eq!(
        MemberMatrix::from_zncc(vec![0, 1], vec![1.0; 3]).unwrap_err(),
        size("zncc", 3)
    );
    assert_eq!(
        MemberMatrix::from_zncc_scales(vec![0, 1], table.clone(), vec![vec![1.0; 5]], vec![2])
            .unwrap_err(),
        size("zncc_coarse[0]", 5)
    );
    assert_eq!(
        MemberMatrix::from_zncc_scales(vec![0, 1], table.clone(), vec![table.clone()], vec![])
            .unwrap_err(),
        length("coarse_factors", 0, "zncc_coarse", 1)
    );
    assert_eq!(
        MemberMatrix::from_zncc_blur_matched(vec![0, 1], table.clone(), vec![1.0; 9]).unwrap_err(),
        size("blur_matched_zncc", 9)
    );
    assert_eq!(
        MemberMatrix::from_zncc_blur_matched(vec![0, 1], vec![1.0; 2], table.clone()).unwrap_err(),
        size("zncc", 2)
    );
    assert!(MemberMatrix::from_zncc_blur_matched(vec![0, 1], table.clone(), table).is_ok());
}

#[test]
fn the_reference_view_reading_refuses_a_member_past_the_views() {
    let scene = Scene::new();
    let views = scene.views();
    let none = Progress::none();
    let mut regions = ViewRegions::new(&scene.source, test_pool());
    let tile = render_view_tile(
        &patch(),
        &views[0],
        &mut regions,
        KP,
        R as usize,
        SamplerChoice::default(),
        &none,
    )
    .unwrap();
    let mut members = vec![
        (0, regions),
        (5, ViewRegions::new(&scene.source, test_pool())),
    ];
    let refused = read_track(
        &patch(),
        &views,
        &mut members,
        &[KP, KP],
        &[&tile, &tile],
        &[None::<TileSemiAxes>; 2],
        |_| None,
        SamplerChoice::default(),
        &ReferenceViewOptions::default(),
        &none,
    )
    .err();
    assert_eq!(
        refused,
        Some(PatchKernelError::Input(view_out_of_range("members", 5)))
    );
}

#[test]
fn the_reference_view_reading_refuses_lists_and_tiles_that_do_not_fit_together() {
    let scene = Scene::new();
    let views = scene.views();
    let none = Progress::none();
    let mut regions = ViewRegions::new(&scene.source, test_pool());
    let tile = render_view_tile(
        &patch(),
        &views[0],
        &mut regions,
        KP,
        R as usize,
        SamplerChoice::default(),
        &none,
    )
    .unwrap();
    let mut short_valid = tile.clone();
    short_valid.valid.pop();
    let mut not_square = tile.clone();
    not_square.samples = Array3::zeros((R as usize, R as usize - 1, 3));
    let mut smaller = tile.clone();
    smaller.samples = Array3::zeros((R as usize - 1, R as usize - 1, 3));
    smaller.valid = vec![true; (R as usize - 1).pow(2)];
    let mut grey = tile.clone();
    grey.samples = Array3::zeros((R as usize, R as usize, 1));
    let semi_axes = [None::<TileSemiAxes>; 2];
    let refused = |keypoints: &[Option<[f64; 2]>],
                   tiles: &[&ViewTile],
                   semi_axes: &[Option<TileSemiAxes>]| {
        let mut members = vec![
            (0, ViewRegions::new(&scene.source, test_pool())),
            (1, ViewRegions::new(&scene.source, test_pool())),
        ];
        read_track(
            &patch(),
            &views,
            &mut members,
            keypoints,
            tiles,
            semi_axes,
            |_| None,
            SamplerChoice::default(),
            &ReferenceViewOptions::default(),
            &none,
        )
        .err()
    };
    let input = |e| Some(PatchKernelError::Input(e));
    let malformed = |position, shape, valid| PatchInputError::MalformedTile {
        argument: "tiles".to_string(),
        position,
        shape,
        valid,
    };
    let mismatch = |resolution, channels| PatchInputError::TileMismatch {
        argument: "tiles".to_string(),
        position: 1,
        resolution,
        channels,
        expected_resolution: R as usize,
        expected_channels: 3,
    };
    let r = R as usize;

    assert_eq!(
        refused(&[KP], &[&tile, &tile], &semi_axes),
        input(length("keypoints", 1, "members", 2))
    );
    assert_eq!(
        refused(&[KP, KP], &[&tile], &semi_axes),
        input(length("tiles", 1, "members", 2))
    );
    assert_eq!(
        refused(&[KP, KP], &[&tile, &tile], &semi_axes[..1]),
        input(length("semi_axes", 1, "members", 2))
    );
    assert_eq!(
        refused(&[KP, KP], &[&tile, &short_valid], &semi_axes),
        input(malformed(1, [r, r, 3], r * r - 1))
    );
    assert_eq!(
        refused(&[KP, KP], &[&not_square, &tile], &semi_axes),
        input(malformed(0, [r, r - 1, 3], r * r))
    );
    assert_eq!(
        refused(&[KP, KP], &[&tile, &smaller], &semi_axes),
        input(mismatch(r - 1, 3))
    );
    assert_eq!(
        refused(&[KP, KP], &[&tile, &grey], &semi_axes),
        input(mismatch(r, 1))
    );
    assert_eq!(refused(&[KP, KP], &[&tile, &tile], &semi_axes), None);
}

#[test]
fn spawning_refuses_a_search_past_the_machine_s_memory() {
    let scene = Scene::new();
    let views = scene.views();
    let params = SpawnParams {
        resolution: R,
        search: 1e7,
        ..SpawnParams::default()
    };
    let refused = spawn_candidate_tracks(
        &views,
        test_pool(),
        &cloud(1),
        &[0],
        &[[0.0, 0.0]],
        &[vec![0, 1, 2]],
        &params,
        &Progress::none(),
    )
    .expect_err("petabytes of search buffers are not available");
    assert!(
        matches!(refused, SpawnError::OutOfMemory { .. }),
        "{refused}"
    );
}

/// A candidate whose views' photographs differ in channel count is refused
/// before anything is read, naming the candidate and the first view that
/// differs, and the views of one candidate need not match another's.
#[test]
fn spawning_refuses_a_candidate_whose_views_differ_in_channel_count() {
    let scene = Scene::new();
    let grey = grey_photograph();
    // Image 1 is grey, images 0 and 2 colour.
    let mut views = scene.views();
    views[1].source = &grey;
    let params = SpawnParams {
        resolution: R,
        min_views: 2,
        ..SpawnParams::default()
    };
    let spawn = |patch_views: &[Vec<u32>], progress: &Progress<'_>| {
        spawn_candidate_tracks(
            &views,
            test_pool(),
            &cloud(1),
            &vec![0; patch_views.len()],
            &vec![[0.0, 0.0]; patch_views.len()],
            patch_views,
            &params,
            progress,
        )
    };
    let refused = spawn(&[vec![0, 2], vec![2, 0, 1]], &Progress::none())
        .expect_err("candidate 1's views differ in channel count");
    assert_eq!(
        refused,
        SpawnError::ChannelCounts {
            candidate: 1,
            view: 1,
            channels: 1,
            first_view: 2,
            first_channels: 3,
        }
    );
    assert!(refused.to_string().contains("patch_views[1]"), "{refused}");
    // Cancelled, so a call that got past the check stops with the
    // cancellation: views of one channel count each pass, the grey view
    // alone in its candidate as well.
    let stop = AtomicBool::new(true);
    let cancelled = Progress::none().cancelled_by(&stop);
    assert_eq!(
        spawn(&[vec![0, 2], vec![1]], &cancelled).err(),
        Some(SpawnError::Photograph(PhotographReadError::Cancelled))
    );
}

#[test]
fn the_stored_bitmap_render_refuses_views_and_keypoints_that_do_not_fit() {
    let scene = Scene::new();
    let views = scene.views();
    let none = Progress::none();
    let params = refine_params();
    let reference = |patch_views: &[u32], keypoints: &[Option<[f64; 2]>]| {
        let mut read: Vec<(u32, ViewRegions<'_>)> = patch_views
            .iter()
            .map(|&v| (v, ViewRegions::new(&scene.source, test_pool())))
            .collect();
        render_reference(
            &patch(),
            &views,
            &mut read,
            keypoints,
            |_| None,
            R,
            SamplerChoice::default(),
            &ReferenceViewOptions::default(),
            &none,
        )
        .err()
    };
    assert_eq!(
        reference(&[0, 5], &[KP, KP]),
        Some(PatchKernelError::Input(view_out_of_range("patch_views", 5)))
    );
    assert_eq!(
        reference(&[0, 1], &[KP]),
        Some(PatchKernelError::Input(length(
            "keypoints",
            1,
            "patch_views",
            2
        )))
    );
    assert_eq!(reference(&[0, 1, 2], &[KP, KP, KP]), None);

    let bitmap = |patch_views: &[u32], keypoints: &[[f64; 2]]| {
        render_patch_bitmap(
            &patch(),
            &views,
            test_pool(),
            patch_views,
            keypoints,
            |_| None,
            &params,
            &none,
        )
    };
    let kp = [160.0, 120.0];
    assert_eq!(
        bitmap(&[0, 5], &[kp, kp]).err(),
        Some(PatchKernelError::Input(view_out_of_range("patch_views", 5)))
    );
    // A single view past the views, or keypoints of the wrong length, is
    // refused before the count of views decides there is no bitmap.
    assert_eq!(
        bitmap(&[7], &[kp]).err(),
        Some(PatchKernelError::Input(view_out_of_range("patch_views", 7)))
    );
    assert_eq!(
        bitmap(&[0, 1], &[kp]).err(),
        Some(PatchKernelError::Input(length(
            "keypoints",
            1,
            "patch_views",
            2
        )))
    );
    assert!(bitmap(&[0, 1, 2], &[kp, kp, kp]).is_ok());
}

#[test]
fn scoring_against_the_bitmap_refuses_a_bitmap_or_tile_of_the_wrong_size() {
    let scene = Scene::new();
    let views = scene.views();
    let none = Progress::none();
    let tile_at = |resolution: usize| {
        render_view_tile(
            &patch(),
            &views[0],
            &mut ViewRegions::new(&scene.source, test_pool()),
            KP,
            resolution,
            SamplerChoice::default(),
            &none,
        )
        .unwrap()
    };
    let (tile, small) = (tile_at(R as usize), tile_at(R as usize - 2));
    let rgba = bitmap_from_tile(&tile);
    let r = R as usize;
    assert_eq!(
        bitmap_planes(&rgba[..rgba.len() - 4], r).err(),
        Some(PatchInputError::BitmapSize {
            argument: "rgba".to_string(),
            len: r * r * 4 - 4,
            resolution: r,
        })
    );
    // A resolution whose square overflows is refused, not wrapped.
    assert!(matches!(
        bitmap_planes(&rgba, usize::MAX),
        Err(PatchInputError::BitmapSize { .. })
    ));
    let planes = bitmap_planes(&rgba, r).unwrap();
    let window = PatchWindow::GaussianDisk { sigma: 0.6 };
    let side = |argument: &str| PatchInputError::TileSide {
        argument: argument.to_string(),
        side: r - 2,
        bitmap_side: r,
    };
    let mut scorer = BitmapScorer::new(&planes, window);
    assert_eq!(
        scorer.score(&small.planes(), None).err(),
        Some(side("observation"))
    );
    assert_eq!(scorer.score_tile(&small, None).err(), Some(side("tile")));
    assert!(scorer.score_tile(&tile, None).is_ok());
    assert_eq!(
        read_view_tile(&small, Some(&mut scorer), false).err(),
        Some(side("tile"))
    );
    assert!(read_view_tile(&tile, Some(&mut scorer), false).is_ok());

    let (whole, part) = (tile.planes(), small.planes());
    assert_eq!(
        score_against_bitmap(&planes, &[&whole, &whole], &[None], None, window).err(),
        Some(length("ellipses", 1, "observations", 2))
    );
    assert_eq!(
        score_against_bitmap(&planes, &[&whole, &part], &[None; 2], None, window).err(),
        Some(side("observations[1]"))
    );
    assert!(score_against_bitmap(&planes, &[&whole, &whole], &[None; 2], None, window).is_ok());
}

#[test]
fn photographs_of_mixed_channel_counts_are_refused_or_left_unpicked_not_panicked() {
    let scene = Scene::new();
    let grey = grey_photograph();
    // Image 1 is grey, images 0 and 2 colour.
    let mut views = scene.views();
    views[1].source = &grey;
    let source = |v: u32| if v == 1 { &grey } else { &scene.source };
    let channels = |v: u32| if v == 1 { 1 } else { 3 };
    let differs = |argument: &str, position: usize, image: u32, first_image: u32| {
        PatchInputError::ChannelCounts {
            argument: argument.to_string(),
            position,
            image,
            channels: channels(image),
            first_image,
            first_channels: channels(first_image),
        }
    };
    // Cancelled, so a kernel that read a photograph before refusing would
    // return the cancellation rather than the refusal.
    let stop = AtomicBool::new(true);
    let cancelled = Progress::none().cancelled_by(&stop);
    let none = Progress::none();

    let refine = |patch_views: &[u32], progress: &Progress<'_>| {
        refine_patch_keypoints(
            &patch(),
            &views,
            test_pool(),
            patch_views,
            None,
            None,
            |_| None,
            &refine_params(),
            progress,
        )
    };
    assert_eq!(
        refine(&[0, 1, 2], &cancelled).err(),
        Some(PatchKernelError::Input(differs("patch_views", 1, 1, 0)))
    );
    assert_eq!(
        refine(&[1, 2], &cancelled).err(),
        Some(PatchKernelError::Input(differs("patch_views", 1, 2, 1)))
    );
    assert!(refine(&[0, 2], &none).is_ok());
    let cloud = cloud(2);
    let refine_batch = |patch_views: &[Vec<u32>]| {
        refine_patch_cloud_keypoints(
            &cloud,
            &views,
            test_pool(),
            patch_views,
            None,
            None,
            None,
            &refine_params(),
            &cancelled,
        )
        .err()
    };
    assert_eq!(
        refine_batch(&[vec![0, 2], vec![2, 1]]),
        Some(PatchKernelError::Input(differs("patch_views[1]", 1, 1, 2)))
    );

    // The localizer searches a view of another channel count than its
    // reference on the channels both carry, but the reference-view rule
    // compares the views' renders with each other, so with no reference given
    // it picks none among views whose photographs differ in channel count.
    let localize = |patch_views: &[u32], reference: Option<usize>| {
        localize_patch_keypoints(
            &patch(),
            &views,
            test_pool(),
            patch_views,
            None,
            reference,
            |_| None,
            &localize_params(),
            &none,
        )
        .expect("localized")
        .reference
    };
    assert_eq!(localize(&[0, 1, 2], None), None);
    assert_eq!(localize(&[0, 1, 2], Some(1)), Some(1));
    assert!(localize(&[0, 2], None).is_some());
    let localized = localize_patch_cloud_keypoints(
        &cloud,
        &views,
        test_pool(),
        &[vec![1, 0], vec![0, 2]],
        None,
        None,
        None,
        &localize_params(),
        &none,
    )
    .expect("localized");
    assert_eq!(localized[0].reference, None);
    assert!(localized[1].reference.is_some());

    let reference = |patch_views: &[u32], progress: &Progress<'_>| {
        let mut read: Vec<(u32, ViewRegions<'_>)> = patch_views
            .iter()
            .map(|&v| (v, ViewRegions::new(source(v), test_pool())))
            .collect();
        render_reference(
            &patch(),
            &views,
            &mut read,
            &vec![KP; patch_views.len()],
            |_| None,
            R,
            SamplerChoice::default(),
            &ReferenceViewOptions::default(),
            progress,
        )
        .err()
    };
    assert_eq!(
        reference(&[0, 1], &cancelled),
        Some(PatchKernelError::Input(differs("patch_views", 1, 1, 0)))
    );
    assert_eq!(reference(&[0, 2], &none), None);
    let kp = [160.0, 120.0];
    let bitmap = |patch_views: &[u32]| {
        render_patch_bitmap(
            &patch(),
            &views,
            test_pool(),
            patch_views,
            &vec![kp; patch_views.len()],
            |_| None,
            &refine_params(),
            &cancelled,
        )
    };
    assert_eq!(
        bitmap(&[2, 0, 1]).err(),
        Some(PatchKernelError::Input(differs("patch_views", 2, 1, 2)))
    );
    // One view is no bitmap, whatever its photograph.
    assert_eq!(bitmap(&[1]), Ok(None));

    // The track references take references of mixed channel counts, but the
    // reference-view rule compares their renders with each other, so with no
    // stored bitmap or reference observation it picks none.
    let build = |images: &[u32]| {
        let mut references: Vec<(u32, ViewRegions<'_>)> = images
            .iter()
            .map(|&v| (v, ViewRegions::new(source(v), test_pool())))
            .collect();
        TrackReferences::build(
            &patch(),
            &views,
            &mut references,
            &vec![kp; images.len()],
            None,
            None,
            |_| None,
            &localize_params(),
            &none,
        )
        .expect("nothing to refuse")
        .err()
    };
    assert_eq!(build(&[0, 1, 2]), Some(NoTemplate::NoReferenceView));
    assert_eq!(build(&[0, 2]), None);
}
