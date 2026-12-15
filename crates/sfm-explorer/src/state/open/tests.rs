// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The open as a background task: its phases, the columns it fills in for
//! display and where they live, what a save of the node then writes, and the
//! minimal copy.

use std::path::{Path, PathBuf};

use sfmtool_core::SfmrReconstruction;

use crate::display_thumbnails::tests::{
    colour_of, is_flat, sift_grey_of, workspace_with_photographs, write_sift_thumbnails,
};
use crate::display_thumbnails::PLACEHOLDER_GREY;
use crate::scene::{PointRef, ReconId};
use crate::state::AppState;
use crate::test_support::{phase_note, phase_rows};

/// Mark `dir` as a workspace and write `recon` into it as `name`.
fn save_into(dir: &Path, recon: &SfmrReconstruction, name: &str) -> PathBuf {
    std::fs::write(dir.join(".sfm-workspace.json"), "{}").unwrap();
    let path = dir.join(name);
    recon
        .save(&path, &sfmtool_core::progress::Progress::none())
        .unwrap();
    path
}

/// A saved `embedded_patches` file with patch frames and inline keypoints but
/// neither thumbnails nor bitmaps, and a textured photograph of each camera's
/// size for every image, so an open has both columns to fill in.
///
/// Crate-visible: the background tests start the real open over it.
pub(crate) fn saved_with_photographs(dir: &Path) -> PathBuf {
    let mut recon = crate::state::edits::tests::projected_embedded_demo(12);
    recon.workspace_dir = dir.to_path_buf();
    std::fs::create_dir_all(dir.join("images")).unwrap();
    let camera = recon.image_set.cameras[0].clone();
    let (w, h) = (camera.width, camera.height);
    for (i, image) in recon.image_set.images.iter_mut().enumerate() {
        image.name = format!("images/photo_{i:02}.png");
        // A pattern rather than a flat field, as the bench fixture's: a render
        // of a flat field is a flat tile, which says nothing about where it
        // was sampled.
        let photo = image::RgbImage::from_fn(w, h, |x, y| {
            let v = ((x % 9) * 14 + (y % 7) * 18 + i as u32 * 5) as u8;
            image::Rgb([v, v.wrapping_add(40), 255 - v])
        });
        photo.save(dir.join(&image.name)).unwrap();
    }
    assert!(recon.image_set.thumbnails_y_x_rgb.is_none());
    assert!(recon.point_set.patch_bitmaps_y_x_rgba.is_none());
    save_into(dir, &recon, "recon.sfmr")
}

/// The newest Action Log entry.
fn newest(state: &AppState) -> &crate::action_log::Entry {
    state.action_log.entries().next_back().expect("an entry")
}

#[test]
fn opening_builds_every_thumbnail_from_the_sift_first_then_the_photographs() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let mut recon = workspace_with_photographs(&dir, &[2, 5]);
    write_sift_thumbnails(&mut recon, &[0, 1, 2], &[0, 1, 2]);
    let n = recon.image_set.images.len();
    let path = save_into(&dir, &recon, "recon.sfmr");

    let mut state = AppState::new();
    let id = state.open_now(&path).expect("the file opens");
    let node = state.node(id).unwrap();
    let display = node.display_thumbnails.as_ref().expect("rows were built");
    let row = |i: usize| display.row(&format!("images/photo_{i:02}.png")).unwrap();
    for i in [0, 1, 2] {
        let g = sift_grey_of(i);
        assert!(is_flat(row(i), [g, g, g]), "row {i} is its .sift copy");
    }
    assert!(is_flat(row(3), colour_of(3)), "row 3 is its photograph");
    assert!(is_flat(row(5), [PLACEHOLDER_GREY; 3]), "row 5 has neither");
    // Display data on the node: the value is the file's, without thumbnails.
    assert!(node.recon().image_set.thumbnails_y_x_rgb.is_none());

    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    assert_eq!(entry.text, format!("Opened recon from {}", path.display()));
    assert_eq!(
        phase_note(&entry.detail, "thumbnails"),
        Some(format!(
            "3 from .sift files, {} from photographs, 1 placeholders",
            n - 4
        )),
    );
}

/// A photograph whose file is removed after the open's read phase read it,
/// with its mipmap, and whose tiles the cache has evicted since, fails the
/// open with the read's error, naming the file, rather than being left out of
/// the render. The 1920 x 1080 photographs are out of core, so the read phase
/// made their mipmaps, which are removed with them.
#[test]
fn an_open_whose_photograph_is_removed_after_its_tiles_were_evicted_fails() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = saved_with_photographs(&dir);
    let recon = SfmrReconstruction::load(&path, &sfmtool_core::progress::Progress::none())
        .expect("the file reads");
    // The paths the open reads: the read canonicalizes the workspace
    // directory, which differs from `dir` where the temp directory is reached
    // through a link or a short name (macOS `/var`, a Windows `RUNNER~1`).
    let photographs: Vec<PathBuf> = recon
        .image_set
        .images
        .iter()
        .map(|image| recon.workspace_dir.join(&image.name))
        .collect();

    let mut state = AppState::new();
    state.photographs = crate::test_support::one_photograph_cache();
    let open = crate::test_support::removing_on_render(
        crate::state::open::open_job(
            vec![path.clone()],
            std::sync::Arc::clone(&state.photographs),
        ),
        photographs.clone(),
    );
    let mipmaps = dir.join(sfmtool_core::camera::mipmap::MIPMAP_DIR_NAME);
    let job: crate::background::Job = Box::new(move |progress| {
        let remove = |event: sfmtool_core::progress::Event<'_>| {
            if let sfmtool_core::progress::Event::Enter {
                phase: "render", ..
            } = event
            {
                let _ = std::fs::remove_dir_all(&mipmaps);
            }
            progress.forward(event);
        };
        open(&progress.tapped(&remove))
    });
    let task = state
        .start_task(
            crate::background::Operation::OPEN,
            None,
            "recon".into(),
            job,
        )
        .unwrap();
    state.finish_background_task(task);
    let error = match &state
        .finished_task(task)
        .expect("the open finished")
        .outcome
    {
        Err(message) => message.clone(),
        Ok(_) => panic!("the open of photographs that are gone succeeded"),
    };
    assert!(
        error.starts_with("Failed to render the patch bitmaps of ")
            && error.contains("a photograph could not be read: ")
            && error.ends_with(" changed while it was being read; run it again")
            // The photograph, or one of its mip level files, which is named
            // after it.
            && photographs.iter().any(|photo| {
                error.contains(&*photo.file_name().unwrap().to_string_lossy())
            }),
        "{error}"
    );
}

#[test]
fn opening_renders_the_patch_bitmaps_a_file_does_not_carry() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = saved_with_photographs(&dir);

    let mut state = AppState::new();
    let id = state.open_now(&path).expect("the file opens");
    let recon = state.node(id).unwrap().recon();
    let bitmaps = recon
        .point_set
        .patch_bitmaps_y_x_rgba
        .as_ref()
        .expect("the open rendered the column");
    assert!(recon.point_set.patch_bitmaps_for_display);
    assert_eq!(bitmaps.shape()[0], recon.point_count());
    // A point two photographs see gets a tile; the demo sees point p from
    // p % 3 + 1 images, so point 1 has two views and point 0 one.
    let tile = |p: usize| bitmaps.index_axis(ndarray::Axis(0), p);
    assert!(
        tile(1).iter().any(|&b| b != 0),
        "a two-view point is rendered"
    );
    assert!(tile(0).iter().all(|&b| b == 0), "a one-view point is not");

    // The file names no reference, so the references are the ones this render
    // picked, each marked as a pick only the display render made, and a save
    // writes the file's -1 for them.
    let on_disk = SfmrReconstruction::load(&path, &sfmtool_core::progress::Progress::none())
        .expect("the file reads");
    assert!(on_disk
        .point_set
        .reference_observations
        .as_ref()
        .expect("framed")
        .iter()
        .all(|&r| r == -1));
    let picked = sfmtool_core::patch::display_bitmaps::render_patch_bitmap_column(
        &on_disk,
        &sfmtool_core::camera::PhotographCache::new(sfmtool_core::camera::PhotographCacheOptions {
            budget_bytes: 0,
            ..Default::default()
        }),
        &sfmtool_core::camera::sampler::RegionPool::for_kernel_call(),
        &sfmtool_core::progress::Progress::none(),
    )
    .expect("not cancelled")
    .expect("photographs read");
    let references = recon
        .point_set
        .reference_observations
        .as_ref()
        .expect("framed");
    assert_eq!(references, &picked.reference_observations);
    assert!(references.iter().any(|&r| r >= 0), "{references:?}");
    let marks = recon
        .point_set
        .display_only_references
        .as_ref()
        .expect("a display column marks its picks");
    for (&r, &mark) in references.iter().zip(marks) {
        assert_eq!(mark, r >= 0);
    }
    assert!(recon
        .to_sfmr_data()
        .reference_observations
        .expect("framed")
        .iter()
        .all(|&r| r == -1));

    let entry = newest(&state);
    let rows = phase_rows(&entry.detail);
    for stage in [
        "patch bitmaps",
        "decode photographs",
        "render",
        "read regions",
        "thumbnails",
    ] {
        assert!(
            rows.iter().any(|(name, _, _)| *name == stage),
            "no {stage} stage in {rows:?}"
        );
    }
    // The render's reads assembled region pyramids, which the note counts.
    let regions = phase_note(&entry.detail, "read regions").expect("a read regions note");
    assert!(
        regions.ends_with("reads on tiles") && !regions.starts_with("0 region pyramids assembled"),
        "{regions}"
    );
}

/// A file without bitmaps that stores references gets display bitmaps rendered
/// from them: each stored reference stands and its observation's tile is the
/// display bitmap, so Track View marks the row the file names. Only a point
/// at -1 gets the display render's own pick, and a save writes the file's
/// column back.
#[test]
fn opening_renders_display_bitmaps_from_the_file_s_references() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let first = saved_with_photographs(&dir);
    let mut recon = SfmrReconstruction::load(&first, &sfmtool_core::progress::Progress::none())
        .expect("the file reads");
    let photographs =
        sfmtool_core::camera::PhotographCache::new(sfmtool_core::camera::PhotographCacheOptions {
            budget_bytes: 0,
            ..Default::default()
        });
    let render = |recon: &SfmrReconstruction| {
        sfmtool_core::patch::display_bitmaps::render_patch_bitmap_column(
            recon,
            &photographs,
            &sfmtool_core::camera::sampler::RegionPool::for_kernel_call(),
            &sfmtool_core::progress::Progress::none(),
        )
        .expect("not cancelled")
        .expect("photographs read")
    };
    let picked = render(&recon);
    // Every point of three or more views names an observation other than the
    // rule's pick; the rest stay at -1.
    let counts = recon.point_set.observation_counts.clone();
    let stored: Vec<i32> = picked
        .reference_observations
        .iter()
        .zip(&counts)
        .map(|(&r, &n)| {
            if r >= 0 && n >= 3 {
                (r + 1) % n as i32
            } else {
                -1
            }
        })
        .collect();
    assert!(stored.iter().any(|&r| r >= 0), "{stored:?}");
    recon.point_set.reference_observations = Some(stored.clone());
    let path = save_into(&dir, &recon, "with_references.sfmr");
    let want = render(&recon);

    let mut state = AppState::new();
    let id = state.open_now(&path).expect("the file opens");
    let opened = state.node(id).unwrap().recon();
    assert!(opened.point_set.patch_bitmaps_for_display);
    assert_eq!(
        opened.point_set.patch_bitmaps_y_x_rgba.as_deref(),
        Some(&want.bitmaps)
    );
    let references = opened
        .point_set
        .reference_observations
        .as_ref()
        .expect("framed");
    let marks = opened
        .point_set
        .display_only_references
        .as_ref()
        .expect("a display column marks its picks");
    for p in 0..references.len() {
        if stored[p] >= 0 {
            assert_eq!(references[p], stored[p], "point {p}");
            assert!(!marks[p], "point {p}");
        } else {
            assert_eq!(references[p], picked.reference_observations[p], "point {p}");
            assert_eq!(marks[p], references[p] >= 0, "point {p}");
        }
    }
    assert_eq!(
        opened
            .to_sfmr_data()
            .reference_observations
            .expect("framed")
            .to_vec(),
        stored
    );
}

/// The open reads the photographs through the viewer's cache, making the
/// mipmaps of the out-of-core 1920 x 1080 photographs, so opening the file
/// again, or anything else that reads them afterwards, reads nothing again.
#[test]
fn a_second_open_reads_the_photographs_from_the_cache() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = saved_with_photographs(&dir);

    let mut state = AppState::new();
    let first = state.open_now(&path).expect("the file opens");
    let n = state.node(first).unwrap().recon().image_count();
    assert_eq!(
        phase_note(&newest(&state).detail, "decode photographs"),
        Some(format!("{n} of {n} read, {n} mipmaps made")),
    );
    let decoded = state.photographs.stats();
    let recon = state.node(first).unwrap().recon();
    assert!(
        (0..n).all(|i| state
            .photographs
            .reads_without_waiting(&crate::state::photograph_path(recon, i).unwrap())),
        "every photograph stays readable from the cache"
    );

    let second = state.open_now(&path).expect("the file opens again");
    assert_eq!(
        phase_note(&newest(&state).detail, "decode photographs"),
        Some(format!("{n} of {n} read, {n} reused from the cache")),
    );
    assert_eq!(
        state.photographs.stats().misses,
        decoded.misses,
        "the second open decoded nothing"
    );
    let column = |id| {
        state
            .node(id)
            .unwrap()
            .recon()
            .point_set
            .patch_bitmaps_y_x_rgba
            .clone()
            .expect("the open rendered the column")
    };
    assert_eq!(
        column(first),
        column(second),
        "the same pixels, the same tiles"
    );
}

/// What the open filled in is not part of the reconstruction: the value keeps
/// the file's content hash, which every point id is minted against, and a save
/// writes the columns the file had.
#[test]
fn the_fill_in_keeps_the_files_identity_and_a_save_writes_its_own_columns() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = saved_with_photographs(&dir);
    let file_hash = sfmtool_sfmr_format::read_sfmr(&path)
        .unwrap()
        .content_hash
        .content_xxh128;

    let mut state = AppState::new();
    let id = state.open_now(&path).expect("the file opens");
    let node = state.node(id).unwrap();
    assert_eq!(node.recon().content_hash.content_xxh128, file_hash);
    assert_eq!(
        node.recon().content_xxh128().unwrap().content_xxh128,
        file_hash,
        "the display column is outside the hash"
    );
    assert_eq!(
        node.edited().base_content_hash().unwrap().content_xxh128,
        file_hash
    );

    // A plain Save with nothing to fold writes the file's own columns back.
    state.save_node(id).expect("a writable path");
    let saved = sfmtool_sfmr_format::read_sfmr(&path).unwrap();
    assert!(saved.patch_bitmaps_y_x_rgba.is_none());
    assert!(saved.thumbnails_y_x_rgb.is_none());
    assert_eq!(saved.content_hash.content_xxh128, file_hash);

    // A save that folds an edit mints a version whose hash is the new file's.
    state
        .delete_point(PointRef::new(id, 3))
        .expect("a live point");
    state.save_node(id).expect("a writable path");
    let saved = sfmtool_sfmr_format::read_sfmr(&path).unwrap();
    assert!(saved.patch_bitmaps_y_x_rgba.is_none());
    let node = state.node(id).unwrap();
    assert_eq!(
        node.edited().base_content_hash().unwrap().content_xxh128,
        saved.content_hash.content_xxh128
    );
    // The session goes on drawing the rendered tiles of the points it kept.
    assert!(node.recon().point_set.patch_bitmaps_for_display);
    assert_eq!(
        node.recon()
            .point_set
            .patch_bitmaps_y_x_rgba
            .as_ref()
            .unwrap()
            .shape()[0],
        node.recon().point_count()
    );
}

/// A file that stores a patch surface opens with it: the display bitmaps are
/// rendered at its resolution, a plain Save writes the file's content back,
/// and a save that folds a point edit moves the rows with their points.
#[test]
fn a_file_with_a_patch_surface_opens_with_it_and_saves_it() {
    const R: usize = 8;
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = saved_with_photographs(&dir);
    let mut data = sfmtool_sfmr_format::read_sfmr(&path).unwrap();
    let mut surface = sfmtool_sfmr_format::PatchSurfaceColumns::default_rows(
        R,
        &sfmtool_sfmr_format::points_with_a_patch_surface(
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
        .unwrap(),
        data.point_indexes.as_slice().unwrap(),
    )
    .unwrap();
    // Measured: each finite point but every fifth excludes its corner texel,
    // whose bit goes to 0, and holds a height of its own at another texel.
    // Every fifth point and every point at infinity stays unmeasured.
    let point_indexes = data.point_indexes.to_vec();
    let measured = |p: usize| !p.is_multiple_of(5) && data.positions_xyzw[[p, 3]] != 0.0;
    for p in 0..surface.height_codes_y_x.shape()[0] {
        if measured(p) {
            surface.height_codes_y_x[[p, 0, 0]] = sfmtool_sfmr_format::PATCH_HEIGHT_EXCLUDED;
            surface.height_codes_y_x[[p, 1, 1]] = (p % 50) as i8 + 1;
            surface.status[p] = sfmtool_sfmr_format::PatchSurfaceStatus::Measured.code();
        }
    }
    assert!(surface.status.iter().any(|&s| s == 0) && surface.status.iter().any(|&s| s == 1));
    for (j, &p) in point_indexes.iter().enumerate() {
        if measured(p as usize) {
            surface.visibility_y_x_bits[[j, 0]] &= !1;
        }
    }
    data.patch_surface = Some(surface.clone());
    sfmtool_sfmr_format::write_sfmr(&path, &mut data).unwrap();
    let file_hash = sfmtool_sfmr_format::read_sfmr(&path)
        .unwrap()
        .content_hash
        .content_xxh128;

    let mut state = AppState::new();
    let id = state.open_now(&path).expect("the file opens");
    let node = state.node(id).unwrap();
    assert_eq!(node.recon().point_set.patch_surface(), Some(&surface));
    // The display render shares the field's texel grid.
    assert!(node.recon().point_set.patch_bitmaps_for_display);
    assert_eq!(
        node.recon()
            .point_set
            .patch_bitmaps_y_x_rgba
            .as_ref()
            .unwrap()
            .shape()[1],
        R
    );

    state.save_node(id).expect("a writable path");
    let saved = sfmtool_sfmr_format::read_sfmr(&path).unwrap();
    assert_eq!(saved.content_hash.content_xxh128, file_hash);
    assert_eq!(saved.patch_surface.as_ref(), Some(&surface));

    // A deleted point's rows go with it, and every other point keeps its own.
    state
        .delete_point(PointRef::new(id, 3))
        .expect("a live point");
    state.save_node(id).expect("a writable path");
    let saved = sfmtool_sfmr_format::read_sfmr(&path)
        .unwrap()
        .patch_surface
        .expect("the save keeps the surface");
    let kept: Vec<usize> = (0..surface.height_codes_y_x.shape()[0])
        .filter(|&p| p != 3)
        .collect();
    assert_eq!(
        saved.height_codes_y_x,
        surface.height_codes_y_x.select(ndarray::Axis(0), &kept)
    );
    let kept_rows: Vec<usize> = (0..point_indexes.len())
        .filter(|&j| point_indexes[j] != 3)
        .collect();
    assert_eq!(
        saved.visibility_y_x_bits,
        surface
            .visibility_y_x_bits
            .select(ndarray::Axis(0), &kept_rows)
    );
    assert_eq!(saved.status, surface.status.select(ndarray::Axis(0), &kept));
}

#[test]
fn a_path_that_is_not_a_file_is_refused_before_anything_starts() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let mut state = AppState::new();
    let error = state
        .start_open(vec![dir.join("there-is-no-such-file.sfmr")])
        .expect_err("refused");
    assert!(error.starts_with("Failed to load "), "{error}");
    assert!(state.running_tasks().next().is_none());
    assert_eq!(state.action_log.entries().count(), 0, "nothing is logged");
}

/// A photograph is refused before the read with what the viewer opens and how
/// to make one from the photographs beside it, not with the reader's ZIP error:
/// `sfm ws init` then `sfm solve` outside a workspace, and `sfm solve` alone
/// inside one, which `sfm ws init` would refuse. A path with a space is quoted
/// in the commands.
#[test]
fn a_photograph_is_refused_with_how_to_make_a_reconstruction() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("my images");
    std::fs::create_dir(&dir).unwrap();
    let photo = dir.join("photo_01.jpg");
    image::RgbImage::new(4, 4).save(&photo).unwrap();
    let mut state = AppState::new();
    let d = dir.display();
    let not_one = format!(
        "Failed to load {}: it is not a .sfmr reconstruction file, which is what SfM \
         Explorer opens.",
        photo.display()
    );
    assert_eq!(
        state.start_open(vec![photo.clone()]).expect_err("refused"),
        format!(
            "{not_one} To make one from the photographs in {d}, run `sfm ws init \"{d}\"` \
             and then `sfm solve --incremental \"{d}\"`."
        )
    );
    // The workspace is above the photographs' directory, as a dataset's
    // `images/` under its workspace is.
    std::fs::write(tmp.path().join(".sfm-workspace.json"), "{}").unwrap();
    assert_eq!(
        state.start_open(vec![photo.clone()]).expect_err("refused"),
        format!(
            "{not_one} To make one from the photographs in {d}, run \
             `sfm solve --incremental \"{d}\"`."
        )
    );
    assert!(state.running_tasks().next().is_none());
    assert_eq!(state.action_log.entries().count(), 0, "nothing is logged");
}

/// A directory is refused before the read, naming the `.sfmr` files it holds
/// directly, or saying how to make one when it holds none: with `sfm ws init`
/// when it is in no workspace, and without when it is one.
#[test]
fn a_directory_is_refused_naming_its_reconstruction_files() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("a scene");
    std::fs::create_dir(&dir).unwrap();
    let mut state = AppState::new();
    let d = dir.display();
    let holds_none = format!(
        "Failed to load {d}: it is a directory. SfM Explorer opens .sfmr reconstruction \
         files, and it holds none. To make one from the photographs in {d}, run"
    );
    assert_eq!(
        state.start_open(vec![dir.clone()]).expect_err("refused"),
        format!("{holds_none} `sfm ws init \"{d}\"` and then `sfm solve --incremental \"{d}\"`.")
    );
    std::fs::write(dir.join(".sfm-workspace.json"), "{}").unwrap();
    assert_eq!(
        state.start_open(vec![dir.clone()]).expect_err("refused"),
        format!("{holds_none} `sfm solve --incremental \"{d}\"`.")
    );
    for name in ["d.sfmr", "b.SFMR", "a.sfmr", "c.sfmr", "photo.jpg"] {
        std::fs::write(dir.join(name), b"").unwrap();
    }
    // A directory named like one is not listed.
    std::fs::create_dir(dir.join("e.sfmr")).unwrap();
    assert_eq!(
        state.start_open(vec![dir.clone()]).expect_err("refused"),
        format!(
            "Failed to load {d}: it is a directory. SfM Explorer opens .sfmr reconstruction \
             files, and it holds 4: a.sfmr, b.SFMR, c.sfmr and 1 more."
        )
    );
    assert!(state.running_tasks().next().is_none());
}

/// The photographs beside a file named without a directory, as on a command
/// line run in their own directory, are in `.`, not in the empty path.
#[test]
fn the_photographs_beside_a_bare_file_name_are_in_the_current_directory() {
    assert_eq!(
        super::photographs_beside(Path::new("photo.jpg")),
        Path::new(".")
    );
    assert_eq!(
        super::photographs_beside(Path::new("images/photo.jpg")),
        Path::new("images")
    );
}

/// A path is one word of a command as it is when it holds only letters,
/// digits and `-_./:+,=@%`, and in double quotes otherwise, a Windows path
/// with its backslashes among them.
#[test]
fn a_path_in_a_suggested_command_is_quoted_only_when_it_needs_it() {
    assert_eq!(
        super::shell_word("/work/ws/images-01_a.b"),
        "/work/ws/images-01_a.b"
    );
    for text in [
        "C:\\work\\images",
        "/work/my images",
        "/work/a&b",
        "/work/(1)",
        "",
    ] {
        assert_eq!(super::shell_word(text), format!("\"{text}\""));
    }
}

/// A damaged file named `.sfmr` goes to the reader and lands with its error,
/// and a ZIP archive under another name is read as a reconstruction.
#[test]
fn a_damaged_sfmr_gets_the_readers_error_and_a_renamed_one_opens() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let damaged = dir.join("damaged.sfmr");
    std::fs::write(&damaged, b"not a reconstruction").unwrap();
    let reader = SfmrReconstruction::load(&damaged, &sfmtool_core::progress::Progress::none())
        .err()
        .expect("the reader refuses it");
    let mut state = AppState::new();
    assert_eq!(
        state.open_now(&damaged).expect_err("the read fails"),
        format!("Failed to load {}: {reader}", damaged.display())
    );

    let recon = workspace_with_photographs(&dir, &[]);
    let saved = save_into(&dir, &recon, "recon.sfmr");
    let renamed = dir.join("recon.bak");
    std::fs::rename(&saved, &renamed).unwrap();
    let photo = dir.join("photo.png");
    image::RgbImage::new(4, 4).save(&photo).unwrap();
    // The File menu and the command line refuse the photograph on a row of
    // its own and open the rest.
    state.open_files(vec![photo.clone(), renamed]);
    state.finish_background_tasks();
    assert_eq!(state.scene.len(), 1, "the renamed file opened");
    assert_eq!(state.scene[0].label, "recon");
    let failed: Vec<&str> = state
        .action_log
        .entries()
        .filter(|entry| entry.failed)
        .map(|entry| entry.text.as_str())
        .collect();
    assert_eq!(failed.len(), 2, "{failed:?}");
    assert!(
        failed[1].starts_with(&format!(
            "Failed to load {}: it is not a .sfmr reconstruction file",
            photo.display()
        )),
        "{failed:?}"
    );
}

/// An open runs from the fast queue: one started while another fast task runs
/// waits behind it and then lands, and one started beside a slow task runs at
/// once.
#[test]
fn an_open_waits_while_the_fast_queue_runs_and_not_the_slow_one() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let recon = workspace_with_photographs(&dir, &[]);
    let path = save_into(&dir, &recon, "recon.sfmr");
    let mut state = AppState::new();
    let first = state.start_open(vec![path.clone()]).expect("nothing runs");
    let queued = state
        .start_open(vec![path.clone()])
        .expect("queued behind the first");
    assert!(
        state.waiting_task(queued).is_some(),
        "the second open did not wait"
    );
    state.finish_background_task(first);
    state.finish_background_task(queued);
    assert_eq!(state.scene.len(), 2, "both opens landed");
    state.close_node(state.scene[1].id).expect("a free node");
    assert_eq!(state.scene.len(), 1);

    // A slow task held open on the node the first open made.
    let node = state.scene[0].id;
    let (gate, held) = std::sync::mpsc::channel::<()>();
    let slow = state
        .start_background_task(
            crate::background::Operation::BUNDLE_ADJUST,
            node,
            Box::new(move |_progress| {
                let _ = held.recv();
                crate::background::Finished::Failed("the fake solve produced nothing".into())
            }),
        )
        .expect("the slow queue is idle");
    let second = state
        .start_open(vec![path])
        .expect("the fast queue is idle while the slow one runs");
    state.finish_background_task(second);
    assert_eq!(state.scene.len(), 2, "the open landed beside the solve");
    assert!(
        state.running_task(slow).is_some(),
        "the solve is still running"
    );
    gate.send(()).expect("the solve is waiting");
    state.finish_background_task(slow);
}

#[test]
fn several_files_open_in_order_as_one_task() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let recon = workspace_with_photographs(&dir, &[]);
    let first = save_into(&dir, &recon, "first.sfmr");
    let second = save_into(&dir, &recon, "second.sfmr");
    let mut state = AppState::new();
    state.open_files(vec![first.clone(), dir.join("gone.sfmr"), second.clone()]);
    state.finish_background_tasks();

    let labels: Vec<&str> = state.scene.iter().map(|n| n.label.as_str()).collect();
    assert_eq!(labels, ["first", "second"]);
    let rows: Vec<(bool, &str)> = state
        .action_log
        .entries()
        .map(|entry| (entry.failed, entry.text.as_str()))
        .collect();
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert!(
        rows[0].0 && rows[0].1.starts_with("Failed to load "),
        "{rows:?}"
    );
    assert_eq!(
        rows[1],
        (
            false,
            format!(
                "Opened first from {}; second from {}",
                first.display(),
                second.display()
            )
            .as_str()
        )
    );
}

/// A node keeps its path spelled the platform's way, whatever spelling opened
/// it: a wire caller's `/` and a `.` component come out as the plain path a
/// native dialog gives, in the node and in the Action Log row.
#[test]
fn an_opened_node_keeps_its_path_spelled_the_platform_s_way() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let recon = workspace_with_photographs(&dir, &[]);
    let plain = save_into(&dir, &recon, "first.sfmr");
    let spelled = PathBuf::from(format!("{}/./first.sfmr", dir.display()));
    assert_ne!(spelled.as_os_str(), plain.as_os_str());

    let mut state = AppState::new();
    let id = state.open_now(&spelled).expect("the file opens");

    let node = state.node(id).expect("the open made a node");
    assert_eq!(
        node.path.as_deref().map(Path::as_os_str),
        Some(plain.as_os_str())
    );
    assert_eq!(
        newest(&state).text,
        format!("Opened first from {}", plain.display())
    );
}

/// A drop on the window opens as File ▸ Open does: its `.sfmr` files in one
/// task, in the order dropped, and a photograph or a directory refused on a
/// row of its own. The drop is emptied, and an empty one opens nothing.
#[test]
fn a_drop_opens_as_file_open_does() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let recon = workspace_with_photographs(&dir, &[]);
    let first = save_into(&dir, &recon, "first.sfmr");
    let second = save_into(&dir, &recon, "second.sfmr");
    let photo = dir.join("photo.png");
    image::RgbImage::new(4, 4).save(&photo).unwrap();
    let folder = dir.join("folder");
    std::fs::create_dir(&folder).unwrap();

    let mut state = AppState::new();
    let mut dropped = vec![second.clone(), photo.clone(), folder.clone(), first.clone()];
    assert!(state.open_dropped(&mut dropped), "a drop to open");
    assert!(dropped.is_empty(), "the drop was not taken: {dropped:?}");
    let running: Vec<String> = state
        .running_tasks()
        .map(|task| task.label.clone())
        .collect();
    assert_eq!(running, ["2 files"], "one open for the two .sfmr files");
    state.finish_background_tasks();

    let labels: Vec<&str> = state.scene.iter().map(|n| n.label.as_str()).collect();
    assert_eq!(labels, ["second", "first"], "in the order dropped");
    let rows: Vec<(bool, &str)> = state
        .action_log
        .entries()
        .map(|entry| (entry.failed, entry.text.as_str()))
        .collect();
    assert_eq!(rows.len(), 3, "{rows:?}");
    assert!(
        rows[0].0
            && rows[0].1.starts_with(&format!(
                "Failed to load {}: it is not a .sfmr reconstruction file",
                photo.display()
            )),
        "{rows:?}"
    );
    assert!(
        rows[1].0
            && rows[1].1.starts_with(&format!(
                "Failed to load {}: it is a directory. SfM Explorer opens .sfmr",
                folder.display()
            )),
        "{rows:?}"
    );
    assert_eq!(
        rows[2],
        (
            false,
            format!(
                "Opened second from {}; first from {}",
                second.display(),
                first.display()
            )
            .as_str()
        )
    );

    assert!(
        !state.open_dropped(&mut dropped),
        "an empty drop opens nothing"
    );
    assert_eq!(state.action_log.entries().count(), 3);
    assert!(state.running_tasks().next().is_none());
}

/// Open the fixture with both columns filled in, and delete a point so the
/// node has an overlay a minimal copy has to fold.
fn opened_and_edited(dir: &Path) -> (AppState, ReconId, PathBuf) {
    let path = saved_with_photographs(dir);
    let mut state = AppState::new();
    let id = state.open_now(&path).expect("the file opens");
    state
        .delete_point(PointRef::new(id, 3))
        .expect("a live point");
    (state, id, path)
}

#[test]
fn save_as_minimal_writes_the_minimal_file_and_leaves_the_node() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let (mut state, id, path) = opened_and_edited(&dir);
    let (versions, disk, points) = {
        let node = state.node(id).unwrap();
        (
            node.history.versions().len(),
            node.history.disk_serial(),
            node.point_count(),
        )
    };
    let out = dir.join("published").join("recon.sfmr");
    std::fs::create_dir_all(out.parent().unwrap()).unwrap();
    state
        .save_minimal_copy(id, &out, None)
        .expect("a writable path");

    let written = sfmtool_sfmr_format::read_sfmr(&out).unwrap();
    assert!(written.thumbnails_y_x_rgb.is_none());
    assert!(written.patch_bitmaps_y_x_rgba.is_none());
    assert!(written.patch_u_halfvec_xyz.is_some(), "the frames stay");
    assert!(written.metadata.workspace.absolute_path.is_empty());
    assert_eq!(written.metadata.workspace.relative_path, "..");
    assert_eq!(written.metadata.operation, "minimal");
    assert_eq!(written.metadata.tool, "sfm-explorer");
    assert!(written.metadata.tool_options.is_empty());
    assert_eq!(written.metadata.point_count as usize, points);

    // The node is exactly where it was: an export, not a save of it.
    let node = state.node(id).unwrap();
    assert_eq!(node.path.as_deref(), Some(path.as_path()));
    assert_eq!(node.label, "recon");
    assert_eq!(node.history.versions().len(), versions);
    assert_eq!(node.history.disk_serial(), disk);
    assert!(node.is_dirty());
    let entry = newest(&state);
    assert!(!entry.failed);
    assert!(
        entry.text.starts_with("Saved a minimal copy of recon at ")
            && entry.text.ends_with(&out.display().to_string()),
        "{}",
        entry.text
    );
}

#[test]
fn a_minimal_copy_over_the_nodes_own_file_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let (mut state, id, path) = opened_and_edited(&dir);
    let before = std::fs::read(&path).unwrap();
    let error = state
        .save_minimal_copy(id, &path, None)
        .expect_err("refused");
    assert!(
        error.contains("cannot replace the file it came from"),
        "{error}"
    );
    assert_eq!(
        std::fs::read(&path).unwrap(),
        before,
        "the file is untouched"
    );
}
