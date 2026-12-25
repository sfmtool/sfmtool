// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The workspace setting the cache reads its photographs under: each
//! workspace root's `mipmap_options`, read once and again when the workspace
//! file changes, and every photograph of a workspace whose file is invalid
//! refused until the file is fixed.

use std::time::{Duration, UNIX_EPOCH};

use crate::camera::sampler::{read_source_rect, test_pool, LevelRect};
use crate::progress::Progress;

use super::tests::{with_budget, write_png};
use super::*;

/// A `mipmap_options` whose `jpeg_quality` is out of range.
const INVALID: &str = r#"{"mipmap_options": {"jpeg_quality": 0,
    "full_resolution_jpeg_quality": 95}}"#;

/// A valid `mipmap_options` of `quality` for the reduced levels. Every test
/// photograph here but those of the last test is in core.
fn valid(quality: u8) -> String {
    format!(
        r#"{{"mipmap_options": {{"jpeg_quality": {quality},
        "full_resolution_jpeg_quality": 95}}}}"#
    )
}

/// Write `text` as the workspace file at `root`, its modification time set to
/// `seconds` after the epoch, so each write in a test has a stamp of its own
/// on every file system.
fn write_workspace(root: &Path, text: &str, seconds: u64) {
    let path = root.join(WORKSPACE_FILE_NAME);
    std::fs::write(&path, text).unwrap();
    std::fs::File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_modified(UNIX_EPOCH + Duration::from_secs(seconds))
        .unwrap();
}

/// Whether `message` names the key at fault in [`INVALID`].
fn names_the_key(message: &str) -> bool {
    message.contains("mipmap_options.jpeg_quality")
}

/// Level 0 of `photograph`, read whole through a render entry point.
fn level_0(photograph: &TiledPhotograph) -> Result<Vec<u8>, PhotographReadError> {
    let (x1, y1) = photograph.layout().level_size(0);
    let rect = LevelRect {
        x0: 0,
        y0: 0,
        x1,
        y1,
    };
    let read = read_source_rect(photograph, test_pool(), 0, rect, &Progress::none())?;
    Ok(read.image().data().to_vec())
}

#[test]
fn an_invalid_mipmap_options_refuses_every_photograph_of_its_workspace() {
    let key = TileKey {
        level: 0,
        col: 0,
        row: 0,
    };
    for budget in [GIB, 0] {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write_workspace(root, INVALID, 1);
        std::fs::create_dir(root.join("images")).unwrap();
        let a = write_png(&root.join("images"), "a.png", 48, 32);
        let b = write_png(&root.join("images"), "b.png", 40, 24);
        let cache = PhotographCache::new(with_budget(budget));

        match cache.get(&a, &Progress::none()) {
            Err(GetError::Workspace(e)) => assert!(names_the_key(&e.to_string()), "{e}"),
            other => panic!("budget {budget}: {:?}", other.map(|_| ())),
        }
        let (found, tally) = cache.get_many(&[&a, &b], &Progress::none()).unwrap();
        assert!(found.iter().all(Option::is_none), "budget {budget}");
        assert_eq!(tally.unreadable, 2, "budget {budget}");

        cache.request_layout(&b, &Progress::none()).unwrap();
        match cache.layout(&b) {
            PeekedLayout::Unreadable(GetError::Workspace(e)) => {
                assert!(names_the_key(&e.to_string()), "{e}")
            }
            other => panic!("budget {budget}: {other:?}"),
        }
        match cache.try_decode_tiles(&b, &[key], &Progress::none()) {
            Err(TileError::Unreadable {
                path,
                why: GetError::Workspace(e),
            }) => {
                assert_eq!(path, b);
                assert!(names_the_key(&e.to_string()), "{e}");
            }
            Err(e) => panic!("budget {budget}: {e}"),
            Ok(_) => panic!("budget {budget}: answered tiles"),
        }
        match cache.get_tile(&a, key, &Progress::none()) {
            Err(TileError::Unreadable {
                why: GetError::Workspace(e),
                ..
            }) => assert!(names_the_key(&e.to_string()), "{e}"),
            Err(e) => panic!("budget {budget}: {e}"),
            Ok(_) => panic!("budget {budget}: answered a tile"),
        }
        assert_eq!(cache.stats().decodes, 0, "budget {budget}");
    }
}

#[test]
fn a_fixed_workspace_file_reads_its_photographs_and_a_broken_one_refuses_them() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write_workspace(root, INVALID, 1);
    let a = write_png(root, "a.png", 48, 32);
    let cache = PhotographCache::new(with_budget(GIB));
    assert!(matches!(
        cache.get(&a, &Progress::none()),
        Err(GetError::Workspace(_))
    ));

    // Fixed: the next `get` decodes the photograph, its own pixels.
    write_workspace(root, &valid(95), 2);
    let photograph = cache.get(&a, &Progress::none()).unwrap();
    assert_eq!(cache.stats().decodes, 1);
    assert_eq!(
        level_0(&photograph).unwrap(),
        ImageU8::read_rgb(&a).unwrap().data()
    );

    // Broken again: the photograph decoded under the valid file is refused,
    // by `get`, by `get_many` and by a read through the photograph answered
    // before, and its tiles are dropped.
    write_workspace(root, INVALID, 3);
    assert!(matches!(
        cache.get(&a, &Progress::none()),
        Err(GetError::Workspace(_))
    ));
    assert_eq!(cache.stats().tiles, 0);
    let (found, _) = cache.get_many(&[&a], &Progress::none()).unwrap();
    assert!(found[0].is_none());
    match level_0(&photograph) {
        Err(PhotographReadError::Unreadable {
            path: Some(path),
            why,
        }) => {
            assert_eq!(path, a);
            assert!(names_the_key(&why), "{why}");
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
    assert_eq!(cache.stats().decodes, 1);
}

#[test]
fn the_workspace_file_is_read_once_per_root_and_again_when_it_changes() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write_workspace(root, &valid(95), 1);
    let photos: Vec<PathBuf> = (0..5)
        .map(|i| write_png(root, &format!("{i}.png"), 48, 32))
        .collect();
    let paths: Vec<&Path> = photos.iter().map(PathBuf::as_path).collect();
    let cache = PhotographCache::new(with_budget(GIB));
    let reads = || cache.shared.workspace_reads.load(Ordering::Relaxed);

    for path in &paths {
        cache.get(path, &Progress::none()).unwrap();
        cache.request_layout(path, &Progress::none()).unwrap();
    }
    cache.get_many(&paths, &Progress::none()).unwrap();
    assert_eq!((reads(), cache.stats().decodes), (1, 5));

    // Written again with the same object: read again, once, and no
    // photograph is decoded again, since the setting is the same.
    write_workspace(root, &valid(95), 2);
    cache.get_many(&paths, &Progress::none()).unwrap();
    assert_eq!((reads(), cache.stats().decodes), (2, 5));

    // Another object: read once more, and every photograph is decoded again
    // under it.
    write_workspace(root, &valid(90), 3);
    cache.get_many(&paths, &Progress::none()).unwrap();
    assert_eq!((reads(), cache.stats().decodes), (3, 10));
}

#[test]
fn a_photograph_over_the_threshold_is_read_from_its_mipmap_at_the_workspace_s_qualities() {
    // A workspace without `mipmap_options` has the default qualities, and
    // one whose object holds the retired threshold reads it with no effect:
    // in both, a photograph with a side over 1536 px is out of core and one
    // of 1536 px is in core.
    let long = crate::camera::mipmap::OUT_OF_CORE_LONG_SIDE;
    assert_eq!(long, 1536);
    for (text, level_quality, full_quality) in [
        (r#"{"version": 2}"#, 95, 95),
        (
            r#"{"version": 2, "mipmap_options": {"out_of_core_long_side": 4096,
                "jpeg_quality": 80, "full_resolution_jpeg_quality": 90}}"#,
            80,
            90,
        ),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write_workspace(root, text, 1);
        let at = write_png(root, "at.png", long, 4);
        let over = write_png(root, "over.png", 4, long + 1);
        let cache = PhotographCache::new(with_budget(GIB));
        let (found, tally) = cache.get_many(&[&at, &over], &Progress::none()).unwrap();
        assert!(found.iter().all(Option::is_some), "{text}");
        assert_eq!((tally.read, tally.mipmaps_made), (1, 1), "{text}");
        assert!(!found[0].as_ref().unwrap().layout().is_out_of_core());
        let layout = found[1].as_ref().unwrap().layout();
        assert!(layout.is_out_of_core(), "{text}");
        // Level 2, 1 x 384, is the first at most one tile on a side; a PNG is
        // not region-readable, so level 0 is stored too.
        assert_eq!(layout.stored_levels(), 2);
        let location = crate::camera::mipmap::mipmap_location(&over).unwrap();
        let options = MipmapOptions {
            jpeg_quality: level_quality,
            full_resolution_jpeg_quality: full_quality,
            gamma: Gamma::SRGB,
        };
        let mut written: Vec<PathBuf> = std::fs::read_dir(location.dir())
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "jpg"))
            .collect();
        written.sort();
        assert_eq!(
            written,
            [
                location.level_path(0, &options),
                location.level_path(1, &options),
                location.level_path(2, &options),
            ],
            "{text}"
        );
    }
}

/// Photographs in core and out of core are averaged through one gamma, their
/// workspace's, and one in no workspace through sRGB: every reduced level in
/// core, and out of core level 1's file, to its JPEG loss, and the levels made
/// in memory from level `K`'s. A change of the gamma is a change of the setting: the
/// next `get` averages anew, and a photograph answered before is refused a
/// tile the cache no longer keeps.
#[test]
fn both_tiers_average_through_the_workspace_s_gamma() {
    /// Each level's one grey value; the photographs are fine checkerboards,
    /// so every reduced level is constant.
    fn grey(photograph: &TiledPhotograph, level: usize) -> u8 {
        let (x1, y1) = photograph.layout().level_size(level);
        let (x0, y0) = (0, 0);
        let rect = LevelRect { x0, y0, x1, y1 };
        let read =
            read_source_rect(photograph, test_pool(), level, rect, &Progress::none()).unwrap();
        let image = read.image();
        assert!(image.data().iter().all(|&v| v == image.data()[0]));
        image.data()[0]
    }
    let checkerboard = |path: &Path, width: u32| {
        let mut image = ImageU8::from_channels(width, 16, 3).unwrap();
        for (i, pixel) in image
            .data_mut()
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .enumerate()
        {
            let (x, y) = (i as u32 % width, i as u32 / width);
            pixel.fill(if (x + y) % 2 == 0 { 0 } else { 255 });
        }
        let png = crate::camera::mipmap::test_support::encode_png(&image);
        std::fs::write(path, png).unwrap();
    };
    let dir = tempfile::tempdir().unwrap();
    let elsewhere = tempfile::tempdir().unwrap();
    let small = dir.path().join("small.png");
    let large = dir.path().join("large.png");
    let outside = elsewhere.path().join("outside.png");
    checkerboard(&small, 64);
    checkerboard(&large, 1600);
    checkerboard(&outside, 64);
    let cache = PhotographCache::new(with_budget(GIB));
    let get = |path: &Path| cache.get(path, &Progress::none()).unwrap();

    let mut before: Option<Arc<TiledPhotograph>> = None;
    for (seconds, gamma, half) in [(1, "\"sRGB\"", 188), (2, "1", 128), (3, "2.0", 180)] {
        let text = format!(
            r#"{{"mipmap_options": {{"jpeg_quality": 95,
            "full_resolution_jpeg_quality": 95, "gamma": {gamma}}}}}"#
        );
        write_workspace(dir.path(), &text, seconds);
        let (in_core, out_of_core) = (get(&small), get(&large));
        assert!(!in_core.layout().is_out_of_core());
        assert!(out_of_core.layout().is_out_of_core());
        for photograph in [&in_core, &out_of_core] {
            let layout = photograph.layout();
            assert_eq!(
                layout.gamma().to_string(),
                gamma.trim_matches('"').trim_end_matches(".0")
            );
            for level in 1..layout.levels() {
                assert_eq!(grey(photograph, level), half, "{gamma} level {level}");
            }
        }
        cache.request_layout(&small, &Progress::none()).unwrap();
        match cache.layout(&small) {
            PeekedLayout::Known(layout) => assert_eq!(*layout, *in_core.layout()),
            other => panic!("{other:?}"),
        }
        assert_eq!(grey(&get(&outside), 1), 188);
        if let Some(before) = before.replace(in_core) {
            match level_0(&before) {
                Err(PhotographReadError::Changed { path }) => assert_eq!(path, small),
                other => panic!("{:?}", other.map(|_| ())),
            }
        }
    }
}
