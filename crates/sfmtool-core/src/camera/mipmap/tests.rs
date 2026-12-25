// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The mip level files on 1600 x 200 synthetic photographs, in a temporary
//! workspace, with tiles of 128: each photograph has a side over the 1536 px
//! threshold, so it is out of core, with levels 1 to 4 stored.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime};

use jpeg_encoder::SamplingFactor;

use super::file::encode_mip_level;
use super::test_support::{encode_jpeg, encode_png, synthetic_rgb, JpegOptions};
use super::*;
use crate::camera::image::ImageU8;
use crate::camera::photograph_cache::{GetError, PhotographCache, PhotographCacheOptions};
use crate::progress::{Event, Progress};
use crate::workspace::WORKSPACE_FILE_NAME;

const TILE: u32 = 128;

fn options(quality: u8) -> MipmapOptions {
    MipmapOptions {
        jpeg_quality: quality,
        full_resolution_jpeg_quality: quality,
        gamma: Gamma::SRGB,
    }
}

/// A temporary workspace whose file has `options`, or no `mipmap_options`,
/// which reads as quality 95 for both.
struct Workspace {
    dir: tempfile::TempDir,
}

impl Workspace {
    fn new(options: Option<MipmapOptions>) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let ws = Self { dir };
        ws.set_options(options);
        ws
    }

    fn root(&self) -> PathBuf {
        crate::workspace::find_workspace_for_path(&self.dir.path().join("x")).unwrap()
    }

    fn set_options(&self, options: Option<MipmapOptions>) {
        let object = options.map_or(String::new(), |o| {
            format!(
                r#", "mipmap_options": {{"jpeg_quality": {},
                    "full_resolution_jpeg_quality": {}, "gamma": {}}}"#,
                o.jpeg_quality,
                o.full_resolution_jpeg_quality,
                serde_json::Value::from(o.gamma)
            )
        });
        std::fs::write(
            self.dir.path().join(WORKSPACE_FILE_NAME),
            format!(r#"{{"version": 2{object}}}"#),
        )
        .unwrap();
    }

    /// Write `bytes` at `relative` and return its path.
    fn photograph(&self, relative: &str, bytes: &[u8]) -> PathBuf {
        let path = self.dir.path().join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn mipmaps(&self) -> PathBuf {
        self.dir.path().join(MIPMAP_DIR_NAME)
    }
}

/// A region-readable JPEG: 4:2:0 with an interval of 50 of the 100 MCUs of
/// a row, 800 px.
fn readable_jpeg() -> Vec<u8> {
    encode_jpeg(
        &synthetic_rgb(1600, 200),
        JpegOptions {
            sampling: SamplingFactor::F_2_2,
            restart_interval: 50,
            ..JpegOptions::default()
        },
    )
}

fn build(photograph: &Path, options: &MipmapOptions) -> BuiltMipmap {
    build_mipmaps(
        photograph,
        None,
        options,
        TILE,
        &Progress::none(),
        &mut |_| {},
    )
    .unwrap()
}

/// [`check_mipmap`] of the photograph as its workspace's file sets it, with
/// the source it was checked against.
fn check_with(photograph: &Path) -> (Result<bool, MipmapError>, MipmapSource) {
    let (layout, location) = photograph_layout(photograph, TILE).unwrap();
    let location = location.expect("out of core");
    let source = MipmapSource::read(photograph, &location).unwrap();
    (
        check_mipmap(&source, &location, &layout, &Progress::none()),
        source,
    )
}

fn check(photograph: &Path) -> Result<bool, MipmapError> {
    check_with(photograph).0
}

fn location(photograph: &Path) -> MipmapLocation {
    mipmap_location(photograph).unwrap()
}

/// Every file under `dir`, with its bytes, sorted by path.
fn files_under(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else {
                let bytes = std::fs::read(&path).unwrap();
                out.push((path, bytes));
            }
        }
    }
    out.sort();
    out
}

/// Rewrite the mip level file at `path` with its record changed by `edit`,
/// re-encoding its own pixels, so a test can make any record on any file
/// system.
fn rewrite_record(path: &Path, edit: impl FnOnce(&mut MipLevelRecord)) {
    let bytes = std::fs::read(path).unwrap();
    let header = super::region::read_header(&bytes).unwrap();
    let segment = header.app15[0].clone();
    let mut record = MipLevelRecord::from_segment(&bytes[segment]).unwrap();
    let expected = ExpectedMipLevel {
        source: record.source.clone(),
        source_width: record.source_width,
        source_height: record.source_height,
        level: record.level as usize,
        width: record.width,
        height: record.height,
        jpeg_quality: record.jpeg_quality,
        gamma: record.gamma,
    };
    let image = MipLevelFile::open(path, &expected)
        .unwrap()
        .decode()
        .unwrap();
    edit(&mut record);
    let encoded = encode_mip_level(&image, false, record.jpeg_quality, &record).unwrap();
    std::fs::write(path, encoded).unwrap();
}

fn set_modified(path: &Path, time: SystemTime) {
    std::fs::File::options()
        .write(true)
        .open(path)
        .unwrap()
        .set_modified(time)
        .unwrap();
}

fn assert_stale(result: Result<bool, MipmapError>, contains: &str) {
    match result {
        Err(MipmapError::Stale { why, .. }) => assert!(why.contains(contains), "{why}"),
        other => panic!("expected stale ({contains}), got {other:?}"),
    }
}

#[test]
fn a_first_build_writes_the_named_levels_and_a_cachedir_tag() {
    let ws = Workspace::new(Some(options(95)));
    let photograph = ws.photograph("images/IMG_0001.JPG", &readable_jpeg());
    let built = build(&photograph, &options(95));
    assert!(built.region_readable);
    assert_eq!(built.not_written, None);
    assert_eq!(built.layout.stored_levels(), 4);

    let images = ws.root().join(MIPMAP_DIR_NAME).join("images");
    let mut names: Vec<String> = std::fs::read_dir(&images)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    assert_eq!(
        names,
        (1..=4)
            .map(|l| format!("IMG_0001.JPG-mip{l}-q95-gsRGB.jpg"))
            .collect::<Vec<_>>()
    );
    let tag = std::fs::read_to_string(ws.mipmaps().join("CACHEDIR.TAG")).unwrap();
    assert!(tag.starts_with("Signature: 8a477f597d28d172789f06886806bc55\n"));
    assert!(
        !files_under(ws.dir.path())
            .iter()
            .any(|(p, _)| p.file_name().unwrap() == ".gitignore"),
        "sfmtool writes no .gitignore"
    );
    // The levels in memory are what the files hold, and decode to their
    // sizes.
    for level in 1..=4 {
        let file = built.level(level).unwrap();
        assert_eq!(
            std::fs::read(location(&photograph).level_path(level, &options(95))).unwrap(),
            file.bytes().as_ref()
        );
        let image = file.decode().unwrap();
        assert_eq!(
            (image.width(), image.height()),
            built.layout.level_size(level)
        );
        assert_eq!(file.record().components, 3);
    }
    assert!(check(&photograph).unwrap());
}

#[test]
fn originals_that_cannot_be_read_by_region_get_a_mip0() {
    let ws = Workspace::new(Some(options(95)));
    let image = synthetic_rgb(1600, 200);
    let progressive = JpegOptions {
        progressive: true,
        restart_interval: 50,
        ..JpegOptions::default()
    };
    // 1600 px at 4:4:4 with one interval per row: 1600 px wide, over the
    // 1024 px a region read allows.
    let wide = encode_jpeg(
        &synthetic_rgb(1600, 16),
        JpegOptions {
            sampling: SamplingFactor::F_1_1,
            restart_interval: 200,
            ..JpegOptions::default()
        },
    );
    for (name, bytes) in [
        ("a.b.png", encode_png(&image)),
        ("progressive.jpg", encode_jpeg(&image, progressive)),
        ("no_dri.jpg", encode_jpeg(&image, JpegOptions::default())),
        ("wide.jpg", wide),
    ] {
        let photograph = ws.photograph(&format!("images/{name}"), &bytes);
        let built = build(&photograph, &options(95));
        assert!(!built.region_readable, "{name}");
        let mip0 = ws
            .mipmaps()
            .join("images")
            .join(format!("{name}-mip0-q95.jpg"));
        assert!(mip0.is_file(), "{name}");
        // `-mip0` is the original's whole decode, encoded once.
        let level0 = built.level(0).unwrap().decode().unwrap();
        let original = ImageU8::read_rgb(&photograph).unwrap();
        assert_eq!(
            (level0.width(), level0.height()),
            (original.width(), original.height())
        );
        assert!(!check(&photograph).unwrap(), "{name}");
        // A missing `-mip0` makes such a mipmap stale.
        std::fs::remove_file(&mip0).unwrap();
        assert_stale(check(&photograph), "cannot be read");
    }
    // The region-readable original has none.
    let readable = ws.photograph("images/r.jpg", &readable_jpeg());
    assert!(build(&readable, &options(95)).level(0).is_none());
    assert!(!ws.mipmaps().join("images/r.jpg-mip0-q95.jpg").exists());
}

#[test]
fn two_builds_give_the_same_bytes() {
    let ws = Workspace::new(Some(options(95)));
    let photograph = ws.photograph("images/a.png", &encode_png(&synthetic_rgb(1600, 200)));
    build(&photograph, &options(95));
    let first = files_under(&ws.mipmaps());
    // A build keeps a current file, so the files go first.
    std::fs::remove_dir_all(ws.mipmaps()).unwrap();
    build(&photograph, &options(95));
    assert_eq!(files_under(&ws.mipmaps()), first);
    assert_eq!(first.len(), 6, "CACHEDIR.TAG, -mip0 and four levels");
}

/// A build tells its caller each level as it is encoded, the coarsest first
/// and before any file is written, then the finer levels and `-mip0` last;
/// a build that finds a level current tells it too, read from its file.
#[test]
fn a_build_tells_each_level_coarsest_first_before_it_is_written() {
    let ws = Workspace::new(Some(options(95)));
    let photograph = ws.photograph("images/a.png", &encode_png(&synthetic_rgb(1600, 200)));
    let coarsest = location(&photograph).level_path(4, &options(95));
    for pass in ["first", "files current"] {
        let mut told = Vec::new();
        build_mipmaps(
            &photograph,
            None,
            &options(95),
            TILE,
            &Progress::none(),
            &mut |file| {
                let level = file.record().level;
                if level == 4 && pass == "first" {
                    assert!(!coarsest.exists(), "the coarsest was written first");
                }
                told.push(level);
            },
        )
        .unwrap();
        assert_eq!(told, [4, 3, 2, 1, 0], "{pass}");
    }
}

#[test]
fn each_staleness_case_is_found_and_made_again() {
    let ws = Workspace::new(Some(options(95)));
    let original = readable_jpeg();
    let photograph = ws.photograph("images/IMG_0001.JPG", &original);
    let mip = |level| location(&photograph).level_path(level, &options(95));
    let fresh = |ws: &Workspace| {
        ws.photograph("images/IMG_0001.JPG", &original);
        build(&photograph, &options(95));
        assert!(check(&photograph).is_ok());
    };
    fresh(&ws);
    let t0 = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);

    // Another length.
    let mut longer = original.clone();
    longer.extend_from_slice(b"more");
    ws.photograph("images/IMG_0001.JPG", &longer);
    assert_stale(check(&photograph), "bytes");
    fresh(&ws);

    // Another time with an equal hash: current, hashing once for the whole
    // mipmap.
    set_modified(&photograph, t0);
    let (result, source) = check_with(&photograph);
    assert!(result.is_ok());
    assert_eq!(source.hashes(), 1);

    // Another time and another hash, of the same length.
    let mut changed = original.clone();
    let at = changed.len() - 10;
    changed[at] ^= 0x01;
    ws.photograph("images/IMG_0001.JPG", &changed);
    set_modified(&photograph, t0 + Duration::from_secs(5));
    assert_stale(check(&photograph), "bytes differ");
    fresh(&ws);

    // A record naming another photograph.
    rewrite_record(&mip(2), |r| r.source = "images/IMG_0002.JPG".to_string());
    assert_stale(check(&photograph), "made from images/IMG_0002.JPG");
    fresh(&ws);

    // A record whose quality or level disagrees with the name.
    rewrite_record(&mip(3), |r| r.jpeg_quality = 90);
    assert_stale(check(&photograph), "quality 90");
    fresh(&ws);
    rewrite_record(&mip(3), |r| r.level = 2);
    assert_stale(check(&photograph), "level 2");
    fresh(&ws);

    // Another region answer than the other levels'.
    rewrite_record(&mip(1), |r| r.region_readable_original = false);
    assert_stale(check(&photograph), "region answer");
    fresh(&ws);

    // Cut short.
    let bytes = std::fs::read(mip(1)).unwrap();
    std::fs::write(mip(1), &bytes[..bytes.len() - 40]).unwrap();
    assert_stale(check(&photograph), "cut short");
    fresh(&ws);

    // No record: a plain JPEG at the name.
    ImageU8::new(800, 100, 3, vec![128; 800 * 100 * 3])
        .unwrap()
        .write(
            &mip(1),
            &crate::camera::image::ImageEncodeOptions::with_jpeg_quality(95),
        )
        .unwrap();
    assert_stale(check(&photograph), "no record");
    fresh(&ws);

    // Missing.
    std::fs::remove_file(mip(4)).unwrap();
    assert_stale(check(&photograph), "cannot be read");
    fresh(&ws);
}

/// A check that hashes the original does so in the phase `hash original`,
/// and a cancel during that hash answers `Cancelled` and keeps no hash, so
/// the next check hashes the original from the start.
#[test]
fn a_hash_cancelled_in_its_phase_keeps_nothing() {
    let ws = Workspace::new(Some(options(95)));
    let photograph = ws.photograph("images/IMG_0001.JPG", &readable_jpeg());
    build(&photograph, &options(95));
    // Another time with an equal hash: the check must hash the original.
    set_modified(
        &photograph,
        SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000),
    );
    let (layout, location) = photograph_layout(&photograph, TILE).unwrap();
    let location = location.expect("out of core");
    let source = MipmapSource::read(&photograph, &location).unwrap();

    let cancel = AtomicBool::new(false);
    let cancel_on_hash = |event: Event<'_>| {
        if let Event::Enter {
            phase: "hash original",
            ..
        } = event
        {
            cancel.store(true, Ordering::Relaxed);
        }
    };
    let progress = Progress::to(&cancel_on_hash).cancelled_by(&cancel);
    let cancelled = check_mipmap(&source, &location, &layout, &progress);
    assert!(cancel.load(Ordering::Relaxed), "the hash opened its phase");
    assert!(
        matches!(cancelled, Err(MipmapError::Cancelled)),
        "{cancelled:?}"
    );
    assert_eq!(source.hashes(), 0, "a cancelled hash keeps nothing");

    let current = check_mipmap(&source, &location, &layout, &Progress::none());
    assert!(current.is_ok(), "{current:?}");
    assert_eq!(source.hashes(), 1, "hashed again, to the end");
}

#[test]
fn a_source_differing_only_in_case_is_decided_by_the_hash() {
    let ws = Workspace::new(Some(options(95)));
    let original = readable_jpeg();
    let photograph = ws.photograph("images/IMG_0001.JPG", &original);
    let mips = |p: &Path| {
        (1..=4)
            .map(|l| location(p).level_path(l, &options(95)))
            .collect::<Vec<_>>()
    };
    let lower_case = |r: &mut MipLevelRecord| r.source = "images/img_0001.jpg".to_string();

    // One original under two spellings: length, time and hash match.
    build(&photograph, &options(95));
    for mip in mips(&photograph) {
        rewrite_record(&mip, lower_case);
    }
    let (result, source) = check_with(&photograph);
    assert!(result.unwrap());
    assert_eq!(source.hashes(), 1, "hashed once for the whole mipmap");
    let (layout, location) = photograph_layout(&photograph, TILE).unwrap();
    check_mipmap(
        &source,
        location.as_ref().unwrap(),
        &layout,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(source.hashes(), 1, "and not again for the same spelling");

    // Two originals sharing a cache file, of other lengths: the build makes
    // its own mipmap over the other's, warning once and naming both.
    build(&photograph, &options(95));
    for mip in mips(&photograph) {
        rewrite_record(&mip, |r| {
            lower_case(r);
            r.source_size += 1;
        });
    }
    assert_stale(check(&photograph), "bytes");
    let warnings = std::sync::Mutex::new(Vec::new());
    let sink = |event: crate::progress::Event<'_>| {
        if let crate::progress::Event::Message { text, .. } = event {
            warnings.lock().unwrap().push(text.to_string());
        }
    };
    build_mipmaps(
        &photograph,
        None,
        &options(95),
        TILE,
        &Progress::to(&sink),
        &mut |_| {},
    )
    .unwrap();
    assert!(check(&photograph).is_ok());
    let warnings = warnings.into_inner().unwrap();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(
        warnings[0].contains("images/IMG_0001.JPG and images/img_0001.jpg"),
        "{warnings:?}"
    );

    // Two originals of equal length and time and another hash.
    for mip in mips(&photograph) {
        rewrite_record(&mip, |r| {
            lower_case(r);
            r.source_xxh128 = "0".repeat(32);
        });
    }
    assert_stale(check(&photograph), "bytes differ");
    build(&photograph, &options(95));
    assert!(check(&photograph).is_ok());
}

#[test]
fn a_quality_change_makes_new_names_and_leaves_the_old_ones_current() {
    let ws = Workspace::new(Some(options(95)));
    let photograph = ws.photograph("images/a.jpg", &readable_jpeg());
    build(&photograph, &options(95));
    let at_95 = files_under(&ws.mipmaps());

    ws.set_options(Some(options(90)));
    assert_stale(check(&photograph), "cannot be read");
    build(&photograph, &options(90));
    assert!(check(&photograph).is_ok());
    assert!(location(&photograph).level_path(1, &options(90)).is_file());

    // Back at 95: the old files are there and current, and nothing is made.
    ws.set_options(Some(options(95)));
    let before = files_under(&ws.mipmaps());
    assert!(check(&photograph).is_ok());
    assert_eq!(files_under(&ws.mipmaps()), before);
    for (path, bytes) in &at_95 {
        assert_eq!(&std::fs::read(path).unwrap(), bytes);
    }
}

/// The threshold a record names is for diagnosis: files whose records name
/// another, as a build under a workspace's retired `out_of_core_long_side`
/// wrote them, are current.
#[test]
fn a_record_of_another_threshold_is_still_current() {
    let ws = Workspace::new(Some(options(95)));
    let photograph = ws.photograph("images/a.jpg", &readable_jpeg());
    let built = build(&photograph, &options(95));
    assert_eq!(built.files[0].record().out_of_core_long_side, 1536);
    for level in 1..=4 {
        rewrite_record(
            &location(&photograph).level_path(level, &options(95)),
            |r| r.out_of_core_long_side = 64,
        );
    }
    assert!(check(&photograph).unwrap());
}

#[test]
fn the_threshold_and_the_workspace_decide_the_tier() {
    // In a workspace without `mipmap_options`, a photograph with a side of
    // 1536 px is in core and one of 1537 px out of core, at quality 95.
    let ws = Workspace::new(None);
    let at = ws.photograph("images/at.png", &encode_png(&synthetic_rgb(1536, 8)));
    let (layout, location) = photograph_layout(&at, TILE).unwrap();
    assert!(!layout.is_out_of_core());
    assert_eq!(location, None);
    let over = ws.photograph("images/over.png", &encode_png(&synthetic_rgb(8, 1537)));
    let (layout, location) = photograph_layout(&over, TILE).unwrap();
    assert!(layout.is_out_of_core());
    assert_eq!(layout.options(), Some(&options(95)));
    assert!(location.is_some());

    // A photograph in no workspace is in core whatever its size.
    let bare = tempfile::tempdir().unwrap();
    let alone = bare.path().join("a.jpg");
    std::fs::write(&alone, readable_jpeg()).unwrap();
    let (layout, location) = photograph_layout(&alone, TILE).unwrap();
    assert!(!layout.is_out_of_core());
    assert_eq!(location, None);

    // With no workspace there is nowhere to write, whatever options a caller
    // passes, and the in-core photographs are read with nothing written.
    assert!(matches!(
        build_mipmaps(
            &alone,
            None,
            &options(95),
            TILE,
            &Progress::none(),
            &mut |_| {}
        ),
        Err(MipmapError::NotOutOfCore { .. })
    ));
    for path in [&at, &alone] {
        let cache = PhotographCache::new(PhotographCacheOptions {
            budget_bytes: 1 << 30,
            ..Default::default()
        });
        assert!(cache.get(path, &Progress::none()).is_ok());
    }
    assert!(!ws.mipmaps().exists());
    assert_eq!(files_under(bare.path()).len(), 1);
}

/// A photograph 1 px high or wide, over the threshold, has no level 1 for a
/// mipmap to store, so it is in core: its layout and the build say so, and
/// the build writes nothing, not even the `-mip0` its PNG would need.
#[test]
fn a_photograph_one_pixel_high_or_wide_is_in_core_and_gets_no_files() {
    let ws = Workspace::new(Some(options(95)));
    for (name, (w, h)) in [("high.png", (1600, 1)), ("wide.png", (1, 1600))] {
        let thin = ws.photograph(&format!("images/{name}"), &encode_png(&synthetic_rgb(w, h)));
        let (layout, location) = photograph_layout(&thin, TILE).unwrap();
        assert!(!layout.is_out_of_core(), "{name}");
        assert_eq!(location, None, "{name}");
        assert!(matches!(
            build_mipmaps(
                &thin,
                None,
                &options(95),
                TILE,
                &Progress::none(),
                &mut |_| {}
            ),
            Err(MipmapError::NotOutOfCore { .. })
        ));
    }
    assert!(!ws.mipmaps().exists());
}

/// The CRC-32 a PNG chunk ends with.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// A PNG whose header says `width` x `height` and whose pixel data is a few
/// bytes of nothing, so only its header can be read.
fn header_only_png(width: u32, height: u32) -> Vec<u8> {
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8; 4], data: &[u8]| {
        png.extend((data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        png.extend_from_slice(&body);
        png.extend(crc32(&body).to_be_bytes());
    };
    let mut ihdr = Vec::new();
    ihdr.extend(width.to_be_bytes());
    ihdr.extend(height.to_be_bytes());
    ihdr.extend([8, 2, 0, 0, 0]);
    chunk(b"IHDR", &ihdr);
    chunk(b"IDAT", &[0, 1, 2, 3]);
    chunk(b"IEND", &[]);
    png
}

#[test]
fn a_side_of_65536_is_refused_from_the_header_in_every_workspace_kind() {
    let small = Workspace::new(Some(options(95)));
    let fits = small.photograph("images/fits.png", &header_only_png(65535, 100));
    let (layout, location) = photograph_layout(&fits, TILE).unwrap();
    assert!(layout.is_out_of_core());
    assert!(location.is_some());

    let without = Workspace::new(None);
    let bare = tempfile::tempdir().unwrap();
    let big = header_only_png(65536, 100);
    let paths = [
        small.photograph("images/big.png", &big),
        without.photograph("images/big.png", &big),
        {
            let p = bare.path().join("big.png");
            std::fs::write(&p, &big).unwrap();
            p
        },
    ];
    let cache = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1 << 30,
        ..Default::default()
    });
    for path in &paths {
        let message = format!(
            "{} is 65536 x 100, and a photograph with a side over 65535 px cannot be read",
            path.display()
        );
        assert_eq!(
            photograph_layout(path, TILE).unwrap_err().to_string(),
            message
        );
        assert_eq!(
            cache
                .get(path, &Progress::none())
                .err()
                .unwrap()
                .to_string(),
            message
        );
        match photograph_layout(path, TILE) {
            Err(MipmapError::TooLarge {
                path: named,
                width: 65536,
                height: 100,
            }) => assert_eq!(&named, path),
            other => panic!("{}: {other:?}", path.display()),
        }
        match cache.get(path, &Progress::none()) {
            Err(GetError::TooLarge {
                path: named,
                width: 65536,
                height: 100,
            }) => assert_eq!(&named, path),
            Err(other) => panic!("{}: {other}", path.display()),
            Ok(_) => panic!("{}: decoded", path.display()),
        }
    }
}

#[test]
fn a_build_answers_in_core_or_too_large_from_the_header_without_decoding() {
    let ws = Workspace::new(Some(options(95)));
    let build = |relative: &str, width: u32, height: u32| {
        let path = ws.photograph(relative, &header_only_png(width, height));
        build_mipmaps(
            &path,
            None,
            &options(95),
            TILE,
            &Progress::none(),
            &mut |_| {},
        )
    };
    // The pixel data of these files does not decode, so the first two
    // answers come from the header alone.
    assert!(matches!(
        build("images/small.png", 64, 40),
        Err(MipmapError::NotOutOfCore { .. })
    ));
    assert!(matches!(
        build("images/big.png", 65536, 100),
        Err(MipmapError::TooLarge {
            width: 65536,
            height: 100,
            ..
        })
    ));
    assert!(matches!(
        build("images/out.png", 1600, 200),
        Err(MipmapError::Source { .. })
    ));
    assert!(!ws.mipmaps().exists());
}

#[test]
fn an_unwritable_mipmap_directory_gives_the_in_memory_equivalent() {
    let bytes = encode_png(&synthetic_rgb(1600, 200));
    let writable = Workspace::new(Some(options(95)));
    let on_disk = writable.photograph("images/a.png", &bytes);
    let written = build(&on_disk, &options(95));

    // A file where the mipmap directory belongs, so nothing can be made in it.
    let blocked = Workspace::new(Some(options(95)));
    let in_memory = blocked.photograph("images/a.png", &bytes);
    std::fs::write(blocked.mipmaps(), b"not a directory").unwrap();
    let built = build(&in_memory, &options(95));
    assert!(built.not_written.is_some());
    assert_eq!(built.files.len(), written.files.len());
    for (a, b) in built.files.iter().zip(&written.files) {
        assert_eq!(a.record().level, b.record().level);
        assert_eq!(a.decode().unwrap().data(), b.decode().unwrap().data());
    }
    assert!(blocked.mipmaps().is_file());
}

#[test]
fn a_cancelled_build_writes_nothing() {
    let ws = Workspace::new(Some(options(95)));
    let photograph = ws.photograph("images/a.jpg", &readable_jpeg());
    let flag = AtomicBool::new(true);
    let progress = Progress::none().cancelled_by(&flag);
    assert!(matches!(
        build_mipmaps(
            &photograph,
            None,
            &options(95),
            TILE,
            &progress,
            &mut |_| {}
        ),
        Err(MipmapError::Cancelled)
    ));
    assert!(!ws.mipmaps().exists());
}

#[test]
fn a_grey_photograph_has_grey_mip_level_files() {
    let ws = Workspace::new(Some(options(95)));
    let grey = ImageU8::new(1600, 200, 3, {
        let rgb = synthetic_rgb(1600, 200);
        rgb.data()
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|p| [p[1]; 3])
            .collect()
    })
    .unwrap();
    let photograph = ws.photograph("images/g.png", &encode_png(&grey));
    let built = build(&photograph, &options(95));
    assert!(built.files.iter().all(|f| f.record().components == 1));
    let level0 = built.level(0).unwrap().decode().unwrap();
    assert!(level0
        .data()
        .as_chunks::<3>()
        .0
        .iter()
        .all(|&[r, g, b]| r == g && g == b));
    assert!(check(&photograph).is_ok());
}

#[test]
fn decoding_bytes_equals_reading_the_file() {
    let dir = tempfile::tempdir().unwrap();
    for (name, bytes) in [
        ("a.jpg", readable_jpeg()),
        ("a.png", encode_png(&synthetic_rgb(1600, 200))),
    ] {
        let path = dir.path().join(name);
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(
            ImageU8::decode_rgb(&bytes).unwrap().data(),
            ImageU8::read_rgb(&path).unwrap().data()
        );
    }
}

#[test]
fn two_threads_building_at_once_leave_current_files() {
    let ws = Workspace::new(Some(options(95)));
    let photograph = ws.photograph("images/a.png", &encode_png(&synthetic_rgb(1600, 200)));
    let builds: Vec<BuiltMipmap> = std::thread::scope(|s| {
        let a = s.spawn(|| build(&photograph, &options(95)));
        let b = s.spawn(|| build(&photograph, &options(95)));
        vec![a.join().unwrap(), b.join().unwrap()]
    });
    for built in &builds {
        assert_eq!(built.not_written, None);
    }
    assert!(!check(&photograph).unwrap());
    for file in &builds[0].files {
        let level = file.record().level as usize;
        assert_eq!(
            std::fs::read(location(&photograph).level_path(level, &options(95))).unwrap(),
            file.bytes().as_ref()
        );
    }
    // No temporary file is left behind.
    assert!(files_under(&ws.mipmaps())
        .iter()
        .all(|(p, _)| !p.to_string_lossy().ends_with(".tmp")));
}

/// The environment variable that makes [`child_build`] build the photograph
/// it names; unset, that test does nothing.
const CHILD_BUILD_VAR: &str = "SFMTOOL_TEST_MIPMAP_CHILD_BUILD";

/// Run by [`two_processes_building_at_once_leave_current_files`] in child
/// processes of the test binary; it is ignored in a normal run.
#[test]
#[ignore = "run as a child process by two_processes_building_at_once_leave_current_files"]
fn child_build() {
    let Some(photograph) = std::env::var_os(CHILD_BUILD_VAR) else {
        return;
    };
    let photograph = PathBuf::from(photograph);
    let (layout, _) = photograph_layout(&photograph, TILE).unwrap();
    let options = *layout.options().unwrap();
    for _ in 0..3 {
        let built = build(&photograph, &options);
        assert_eq!(built.not_written, None);
    }
}

#[test]
fn two_processes_building_at_once_leave_current_files() {
    let ws = Workspace::new(Some(options(95)));
    let photograph = ws.photograph("images/a.png", &encode_png(&synthetic_rgb(1600, 200)));
    let built = build(&photograph, &options(95));
    // Hold a file open while the children rename over it: a reader keeps an
    // open file, and that must not block another process's write. The held
    // Every file is made stale first, so the children make each again rather
    // than keep it and both write every file; a rename the held file blocked
    // would not count as written and the children would report it in
    // `not_written`.
    for file in &built.files {
        let level = file.record().level as usize;
        rewrite_record(
            &location(&photograph).level_path(level, &options(95)),
            |r| r.source_size += 1,
        );
    }
    let held_path = location(&photograph).level_path(1, &options(95));
    let held = std::fs::File::open(&held_path).unwrap();
    let exe = std::env::current_exe().unwrap();
    let children: Vec<_> = (0..2)
        .map(|_| {
            std::process::Command::new(&exe)
                .args(["camera::mipmap::tests::child_build", "--exact", "--ignored"])
                .env(CHILD_BUILD_VAR, &photograph)
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    for child in children {
        let out = child.wait_with_output().unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "{stdout}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    drop(held);
    assert!(!check(&photograph).unwrap());
    for file in &built.files {
        let level = file.record().level as usize;
        assert_eq!(
            std::fs::read(location(&photograph).level_path(level, &options(95))).unwrap(),
            file.bytes().as_ref()
        );
    }
}

/// A change of the workspace's gamma makes the reduced levels stale and
/// `-mip0` not: a build then makes every reduced level again, averaged
/// through the new gamma, and reads the `-mip0` that is there. A file made
/// under another gamma is not current under a name of this one, nor is a file
/// at the name an older build gave it, whose record names no gamma.
#[test]
fn a_gamma_change_makes_the_reduced_levels_again_and_keeps_mip0() {
    let of = |gamma| MipmapOptions {
        gamma,
        ..options(95)
    };
    let srgb = of(Gamma::SRGB);
    let power = of(Gamma::power(2.2).unwrap());
    let ws = Workspace::new(Some(srgb));
    let png = encode_png(&synthetic_rgb(1600, 200));
    let photograph = ws.photograph("images/a.png", &png);
    let built = build(&photograph, &srgb);
    assert_eq!(built.level(0).unwrap().record().gamma, None);
    let mip0 = location(&photograph).level_path(0, &srgb);
    // Built from here on, `-mip0` is found, not made: its bytes are kept even
    // where a new file's would differ.
    rewrite_record(&mip0, |r| r.sfmtool_version = "older".to_string());

    ws.set_options(Some(power));
    assert_stale(check(&photograph), "cannot be read");
    // A file of the other gamma, and one that names none, at the new name.
    let coarsest = |options| location(&photograph).level_path(4, options);
    std::fs::copy(coarsest(&srgb), coarsest(&power)).unwrap();
    assert_stale(
        check(&photograph),
        "its record says gamma sRGB and its name gamma 2.2",
    );
    rewrite_record(&coarsest(&power), |r| r.gamma = None);
    assert_stale(
        check(&photograph),
        "its record says no gamma and its name gamma 2.2",
    );

    let built = build(&photograph, &power);
    assert!(!check(&photograph).unwrap());
    assert_eq!(built.level(0).unwrap().record().sfmtool_version, "older");
    let mut exact = synthetic_rgb(1600, 200);
    for level in 1..=4 {
        exact = exact.downsample_2x(power.gamma).unwrap();
        let made = built.level(level).unwrap();
        assert_eq!(made.record().gamma, Some(power.gamma));
        let expected = encode_mip_level(&exact, false, 95, made.record()).unwrap();
        assert_eq!(made.bytes()[..], expected[..], "level {level}");
    }

    ws.set_options(Some(srgb));
    assert!(!check(&photograph).unwrap(), "the old files stay current");
}
