// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `check_mipmaps` on 1600 x 200 synthetic photographs, over the 1536 px
//! threshold, in a temporary workspace, with tiles of 128.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use super::*;
use crate::camera::image::ImageU8;
use crate::camera::mipmap::test_support::{encode_png, make_mipmap, synthetic_rgb, TestWorkspace};

const TILE: u32 = 128;

/// Every file under `dir`, with its bytes, sorted by path.
fn snapshot(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else {
                out.push((path.clone(), std::fs::read(&path).unwrap()));
            }
        }
    }
    out.sort();
    out
}

/// A 1600 x 200 photograph other than `synthetic_rgb`'s.
fn other_rgb() -> ImageU8 {
    let image = synthetic_rgb(1600, 200);
    let data = image.data().iter().map(|v| v ^ 0x55).collect();
    ImageU8::new(1600, 200, 3, data).unwrap()
}

/// Each photograph is reported in the one list its files put it in, and
/// nothing is written, not even a mipmap directory for the missing ones.
#[test]
fn check_mipmaps_reports_each_photograph_and_writes_nothing() {
    let ws = TestWorkspace::new(Some(95));
    let png = encode_png(&synthetic_rgb(1600, 200));
    let current = ws.write("images/current.png", &png);
    let missing = ws.write("images/missing.png", &png);
    let stale = ws.write("images/stale.png", &png);
    let small = ws.write("images/small.png", &encode_png(&synthetic_rgb(60, 40)));
    let gone = ws.root().join("images/gone.png");
    make_mipmap(&current, TILE);
    make_mipmap(&stale, TILE);
    // Another photograph of the same size at the same path.
    std::fs::write(&stale, encode_png(&other_rgb())).unwrap();
    let before = snapshot(ws.dir.path());

    let paths = [
        current.as_path(),
        missing.as_path(),
        stale.as_path(),
        small.as_path(),
        gone.as_path(),
    ];
    let report = check_mipmaps(&paths, TILE, &Progress::none()).unwrap();

    assert_eq!(report.current, vec![current]);
    assert_eq!(report.missing, vec![missing]);
    let [(stale_path, why)] = &report.stale[..] else {
        panic!("one stale photograph: {:?}", report.stale);
    };
    assert_eq!(stale_path, &stale);
    assert!(
        why.starts_with("stale.png-mip4-q95.jpg is not current: "),
        "{why}"
    );
    assert_eq!(report.in_core, vec![small]);
    let [(failed, _)] = &report.failed[..] else {
        panic!("one failure: {:?}", report.failed);
    };
    assert_eq!(failed, &gone);
    assert_eq!(snapshot(ws.dir.path()), before);
}

/// A photograph whose mipmap was made at another quality is missing, and a
/// workspace without the object reads quality 95: missing until a mipmap is
/// made at 95, which is then current.
#[test]
fn a_mipmap_of_another_quality_is_missing_and_no_object_reads_quality_95() {
    let ws = TestWorkspace::new(Some(90));
    let photograph = ws.write("a.png", &encode_png(&synthetic_rgb(1600, 200)));
    make_mipmap(&photograph, TILE);
    ws.set_quality(Some(95));
    let paths = [photograph.as_path()];
    let report = check_mipmaps(&paths, TILE, &Progress::none()).unwrap();
    assert_eq!(report.missing, vec![photograph.clone()]);

    ws.set_quality(None);
    let report = check_mipmaps(&paths, TILE, &Progress::none()).unwrap();
    assert_eq!(report.missing, vec![photograph.clone()]);
    make_mipmap(&photograph, TILE);
    assert!(ws.mipmap("a.png-mip1-q95.jpg").is_file());
    let report = check_mipmaps(&paths, TILE, &Progress::none()).unwrap();
    assert_eq!(report.current, vec![photograph]);
}

/// A cancelled check answers `Cancelled`.
#[test]
fn a_cancelled_check_answers_cancelled() {
    let ws = TestWorkspace::new(Some(95));
    let photograph = ws.write("a.png", &encode_png(&synthetic_rgb(1600, 200)));
    let cancel = std::sync::atomic::AtomicBool::new(true);
    let progress = Progress::none().cancelled_by(&cancel);
    assert!(matches!(
        check_mipmaps(&[photograph.as_path()], TILE, &progress),
        Err(Cancelled)
    ));
}

/// The `images` counts arrive in order whichever worker checks a photograph
/// first: a sink that holds an earlier count longer than a later one, as a
/// slow sink on a busy machine might, still records them in order, since the
/// check counts and reports under one lock. Eight small photographs, read no
/// further than their headers, on four workers.
#[test]
fn the_counts_of_images_arrive_in_order_from_parallel_workers() {
    let ws = TestWorkspace::new(Some(95));
    let png = encode_png(&synthetic_rgb(60, 40));
    let paths: Vec<PathBuf> = (0..8)
        .map(|i| ws.write(&format!("images/{i}.png"), &png))
        .collect();
    let paths: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let counts = Mutex::new(Vec::new());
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
    let report = pool
        .install(|| check_mipmaps(&paths, TILE, &Progress::to(&sink)))
        .unwrap();
    assert_eq!(report.in_core.len(), 8);
    assert_eq!(counts.into_inner().unwrap(), (1..=8).collect::<Vec<u64>>());
}

/// A photograph one pixel high and over the threshold stores no reduced
/// level (`K` = 0), so the photograph cache reads it whole in core and its
/// `build_mipmaps`, what `sfm ws mipmaps` runs, makes no file for it. The
/// check then reports it in core, as the build does, rather than missing
/// after every build.
#[test]
fn a_photograph_too_thin_to_store_a_level_is_in_core_after_a_build() {
    use crate::camera::photograph_cache::{PhotographCache, PhotographCacheOptions};
    let ws = TestWorkspace::new(Some(95));
    let photograph = ws.write("thin.png", &encode_png(&synthetic_rgb(1600, 1)));
    let cache = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 0,
        tile_size: TILE,
        ..PhotographCacheOptions::default()
    });
    let paths = [photograph.as_path()];
    let built = cache.build_mipmaps(&paths, &Progress::none()).unwrap();
    assert_eq!(built.in_core, vec![photograph.clone()]);
    let report = check_mipmaps(&paths, TILE, &Progress::none()).unwrap();
    assert_eq!(report.in_core, vec![photograph]);
}
