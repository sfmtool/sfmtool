// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What a detailed operation reports of its reads of photographs
//! ([`report_photograph_reads`]): the render entry points' reads by how each
//! reached its pixels, and the cache's kept tiles, tile misses and whole
//! decodes, on small in-core PNGs and on the out-of-core photographs of
//! `mipmap_tests`.

use std::sync::Mutex;

use crate::camera::photograph_read_totals::{report_photograph_reads, PhotographReadTotals};
use crate::camera::sampler::{
    affine_map, read_source_rect, render_source_tile, LevelRect, RegionPool, Sampler, ViewRegions,
};
use crate::progress::{Event, Progress};

use super::mipmap_tests::{build, cache_of, readable_jpeg, Workspace, TILE};
use super::tests::{with_budget, write_png};
use super::*;

/// What a run reported: each phase that closed, as its path from the top
/// (`photograph cache/kept tiles`) with its note, and each message.
#[derive(Default)]
struct Reported {
    open: Vec<String>,
    rows: Vec<(String, String)>,
    messages: Vec<String>,
}

impl Reported {
    /// The note of the row at `path`, or `None` when it was not reported.
    fn note(&self, path: &str) -> Option<&str> {
        let mut found = self.rows.iter().filter(|(p, _)| p == path);
        let note = found.next().map(|(_, note)| note.as_str());
        assert!(found.next().is_none(), "{path} was reported twice");
        note
    }

    fn paths(&self) -> Vec<&str> {
        self.rows.iter().map(|(p, _)| p.as_str()).collect()
    }
}

/// Run `operation` under [`report_photograph_reads`] with a `Progress` that
/// is detailed or not, and answer what it returned and what was reported.
/// The phases are reported from one thread, so a stack names their paths.
fn reported<R>(detailed: bool, operation: impl FnOnce(&Progress<'_>) -> R) -> (R, Reported) {
    let seen = Mutex::new(Reported::default());
    let sink = |event: Event<'_>| {
        let mut seen = seen.lock().unwrap();
        match event {
            Event::Enter { phase, depth } => {
                seen.open.truncate(usize::from(depth));
                seen.open.push(phase.to_string());
            }
            Event::Leave { note, .. } => {
                let path = seen.open.join("/");
                seen.rows.push((path, note.unwrap_or("").to_string()));
                seen.open.pop();
            }
            Event::Message { text, .. } => seen.messages.push(text.to_string()),
            _ => {}
        }
    };
    let progress = Progress::to(&sink).detailed(detailed);
    let result = report_photograph_reads(&progress, operation);
    (result, seen.into_inner().unwrap())
}

/// Three renders of one view of each of `paths` through `cache`: the first
/// assembles the view's regions and the next two reuse them. Answers every
/// rendered pixel.
fn render_thrice(cache: &PhotographCache, paths: &[&Path], progress: &Progress<'_>) -> Vec<u8> {
    let (found, _) = cache.get_many(paths, progress).unwrap();
    let pool = RegionPool::with_capacity(1 << 20);
    let mut pixels = Vec::new();
    for photograph in found {
        let photograph = photograph.expect("the photograph decodes");
        let mut view = ViewRegions::new(&photograph, &pool);
        for _ in 0..3 {
            let mut map = affine_map(8, [1.0, 0.0, 20.0, 0.0, 1.0, 10.0], 0);
            let tile =
                render_source_tile(&mut view, &mut map, Sampler::Bilinear, progress).unwrap();
            pixels.extend_from_slice(tile.data());
        }
    }
    pixels
}

/// A cold cache decodes each photograph whole and the renders read its kept
/// tiles; a second operation on the warm cache decodes nothing. Each
/// operation's totals are its own.
#[test]
fn a_cold_cache_reports_whole_decodes_and_a_warm_one_only_kept_tiles() {
    let dir = tempfile::tempdir().unwrap();
    let a = write_png(dir.path(), "a.png", 96, 64);
    let b = write_png(dir.path(), "b.png", 96, 64);
    let cache = PhotographCache::new(with_budget(1 << 30));
    let paths = [a.as_path(), b.as_path()];

    let (cold_pixels, cold) = reported(true, |p| render_thrice(&cache, &paths, p));
    assert_eq!(cold.messages.len(), 1, "{:?}", cold.messages);
    assert!(
        cold.messages[0].contains("summed over every read on every worker thread"),
        "{:?}",
        cold.messages
    );
    assert_eq!(cold.note("photograph reads"), Some("6 reads"));
    assert_eq!(
        cold.note("photograph reads/reused regions"),
        Some("4 reads")
    );
    // Each view's regions: the 8 x 8 px the map reads and its bilinear
    // neighbours, grown by the reuse margin and clipped to the level.
    let assembled = cold
        .note("photograph reads/assembled regions")
        .expect("two views assembled their regions");
    assert!(assembled.starts_with("2 reads, "), "{assembled}");
    assert_eq!(
        cold.note("photograph reads/assembled regions/assemble"),
        Some("2 pyramids")
    );
    assert_eq!(cold.note("photograph reads/tile path"), None);
    assert_eq!(
        cold.note("photograph cache"),
        Some("2 tile reads, 2 whole decodes")
    );
    // Each assembly read the one level-0 tile its regions lie in.
    assert_eq!(
        cold.note("photograph cache/kept tiles"),
        Some("2 reads, 2 tiles")
    );
    assert_eq!(
        cold.note("photograph cache/whole decodes"),
        Some(format!("2 photographs, {} bytes", 2 * 96 * 64 * 3).as_str())
    );
    assert_eq!(
        cold.note("photograph cache/whole decodes/read and decode"),
        Some("2 files")
    );
    assert_eq!(
        cold.note("photograph cache/whole decodes/cut tiles"),
        Some("2 photographs")
    );
    assert_eq!(cold.note("photograph cache/tile misses"), None);

    let (warm_pixels, warm) = reported(true, |p| render_thrice(&cache, &paths, p));
    assert_eq!(warm_pixels, cold_pixels);
    assert_eq!(warm.note("photograph reads"), Some("6 reads"));
    assert_eq!(
        warm.note("photograph cache"),
        Some("2 tile reads, 0 whole decodes")
    );
    assert_eq!(
        warm.note("photograph cache/kept tiles"),
        Some("2 reads, 2 tiles")
    );
    assert_eq!(warm.note("photograph cache/whole decodes"), None);
    assert_eq!(cache.stats().decodes, 2);
}

/// Without detail nothing is summed and nothing is reported, and the pixels
/// are those a detailed run reads.
#[test]
fn a_run_without_detail_sums_and_reports_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let a = write_png(dir.path(), "a.png", 96, 64);
    let paths = [a.as_path()];
    let run = |detailed: bool| {
        let cache = PhotographCache::new(with_budget(1 << 30));
        reported(detailed, |p| {
            let carried = p.tally::<PhotographReadTotals>().is_some();
            (render_thrice(&cache, &paths, p), carried)
        })
    };
    let ((plain_pixels, plain_carried), plain) = run(false);
    let ((detailed_pixels, detailed_carried), detailed) = run(true);
    assert!(!plain_carried);
    assert!(detailed_carried);
    assert_eq!(plain.paths(), Vec::<&str>::new());
    assert_eq!(plain.messages, Vec::<String>::new());
    assert!(detailed.note("photograph reads").is_some());
    assert_eq!(plain_pixels, detailed_pixels);
    // A `Progress` that reports to nobody is not summed for either.
    let carried = report_photograph_reads(&Progress::none().detailed(true), |p| {
        p.tally::<PhotographReadTotals>().is_some()
    });
    assert!(!carried);
}

/// A call inside another's reports nothing of its own: the reads are the
/// enclosing operation's, reported once.
#[test]
fn a_nested_call_adds_to_the_enclosing_totals() {
    let dir = tempfile::tempdir().unwrap();
    let a = write_png(dir.path(), "a.png", 96, 64);
    let cache = PhotographCache::new(with_budget(1 << 30));
    let ((), seen) = reported(true, |p| {
        report_photograph_reads(p, |p| {
            render_thrice(&cache, &[a.as_path()], p);
        });
        render_thrice(&cache, &[a.as_path()], p);
    });
    assert_eq!(seen.messages.len(), 1);
    assert_eq!(seen.note("photograph reads"), Some("6 reads"));
    assert_eq!(
        seen.note("photograph cache/whole decodes/cut tiles"),
        Some("1 photograph")
    );
}

/// A read whose regions the pool cannot hold takes the tile path, and each
/// tile it fetches is a kept-tile read of the cache.
#[test]
fn a_read_the_pool_cannot_hold_is_counted_on_the_tile_path() {
    let dir = tempfile::tempdir().unwrap();
    let a = write_png(dir.path(), "a.png", 96, 64);
    let cache = PhotographCache::new(with_budget(1 << 30));
    let ((), seen) = reported(true, |p| {
        let photograph = cache.get(&a, p).unwrap();
        let pool = RegionPool::with_capacity(0);
        let mut view = ViewRegions::new(&photograph, &pool);
        let mut map = affine_map(8, [1.0, 0.0, 20.0, 0.0, 1.0, 10.0], 0);
        render_source_tile(&mut view, &mut map, Sampler::Bilinear, p).unwrap();
    });
    assert_eq!(seen.note("photograph reads"), Some("1 read"));
    assert_eq!(seen.note("photograph reads/tile path"), Some("1 read"));
    assert_eq!(seen.note("photograph reads/assembled regions"), None);
    assert_eq!(
        seen.note("photograph cache/kept tiles"),
        Some("1 read, 1 tile")
    );
}

/// The rectangle of `level` from `x0` to `x1` across and one tile down, or
/// the level's height when that is less.
fn top_row(photograph: &TiledPhotograph, level: usize, x0: u32, x1: u32, p: &Progress<'_>) {
    let rect = LevelRect {
        x0,
        y0: 0,
        x1,
        y1: TILE.min(photograph.layout().level_size(level).1),
    };
    let pool = RegionPool::with_capacity(1 << 20);
    read_source_rect(photograph, &pool, level, rect, p).unwrap();
}

/// An out-of-core photograph is read a tile at a time from its mip level
/// files: a cold read is a tile miss that opens the level's file and decodes
/// the tiles it asked for, and a read of the same tiles again is answered
/// from the kept ones. Nothing is decoded whole.
#[test]
fn an_out_of_core_photograph_reports_its_tile_misses() {
    let workspace = Workspace::new();
    let path = workspace.photograph("a.jpg", &readable_jpeg());
    build(&path);
    let cache = cache_of(1 << 30);

    // Level 1 is 800 x 100: two tiles of 128 across its top row, then the
    // same two again.
    let ((), cold) = reported(true, |p| {
        let photograph = cache.get(&path, p).unwrap();
        top_row(&photograph, 1, 0, 2 * TILE, p);
        top_row(&photograph, 1, 0, 2 * TILE, p);
    });
    assert_eq!(
        cold.note("photograph reads/assembled regions/assemble"),
        Some("2 pyramids")
    );
    assert_eq!(
        cold.note("photograph cache"),
        Some("2 tile reads, 0 whole decodes")
    );
    assert_eq!(
        cold.note("photograph cache/kept tiles"),
        Some("1 read, 2 tiles")
    );
    // Each tile is its 128 x 100 core, the level's whole height, with a
    // one-pixel border, in RGB; the border of the first is clipped at the
    // level's left and top edges and filled by repeating them, so both are
    // 130 x 102.
    assert_eq!(
        cold.note("photograph cache/tile misses"),
        Some(
            format!(
                "1 read, 2 tiles and 0 coarse levels decoded, {} bytes",
                2 * 130 * 102 * 3
            )
            .as_str()
        )
    );
    let opened = cold
        .note("photograph cache/tile misses/open files")
        .expect("level 1's file was opened");
    assert!(opened.starts_with("1 file entry, "), "{opened}");
    assert_eq!(
        cold.note("photograph cache/tile misses/decode"),
        Some("2 decodes")
    );
    assert_eq!(
        cold.note("photograph cache/tile misses/cut tiles"),
        Some("2 cuts")
    );
    assert_eq!(cold.note("photograph cache/whole decodes"), None);

    // Warm: the same tiles are kept.
    let ((), warm) = reported(true, |p| {
        let photograph = cache.get(&path, p).unwrap();
        top_row(&photograph, 1, 0, 2 * TILE, p);
    });
    assert_eq!(
        warm.note("photograph cache/kept tiles"),
        Some("1 read, 2 tiles")
    );
    assert_eq!(warm.note("photograph cache/tile misses"), None);
    assert_eq!(cache.stats().decodes, 0);

    // A read of the coarsest stored level (4, 100 x 12) finds its tile not
    // kept and cuts every coarse tile, levels 4 to 7, from one decode of that
    // level, whose file entry the cache kept when it checked the mipmap, so
    // no file is opened.
    let ((), coarse) = reported(true, |p| {
        let photograph = cache.get(&path, p).unwrap();
        let rect = LevelRect {
            x0: 0,
            y0: 0,
            x1: 100,
            y1: 12,
        };
        let pool = RegionPool::with_capacity(1 << 20);
        read_source_rect(&photograph, &pool, 4, rect, p).unwrap();
    });
    // The tiles with their borders: 102 x 14, 52 x 8, 27 x 5 and 14 x 3, in
    // RGB.
    assert_eq!(
        coarse.note("photograph cache/tile misses"),
        Some(
            format!(
                "1 read, 0 tiles and 1 coarse level decoded, {} bytes",
                (102 * 14 + 52 * 8 + 27 * 5 + 14 * 3) * 3
            )
            .as_str()
        )
    );
    assert_eq!(
        coarse.note("photograph cache/tile misses/decode"),
        Some("1 decode")
    );
    assert_eq!(
        coarse.note("photograph cache/tile misses/cut tiles"),
        Some("1 cut")
    );
    assert_eq!(coarse.note("photograph cache/tile misses/open files"), None);
    assert_eq!(coarse.note("photograph cache/kept tiles"), None);
}

/// Under a budget that keeps one tile, a tile read again after another
/// pushed it out is decoded again, and its level's file opened again, and
/// the totals say so.
#[test]
fn a_tile_decoded_twice_in_one_operation_is_counted_as_decoded_again() {
    let workspace = Workspace::new();
    let path = workspace.photograph("a.jpg", &readable_jpeg());
    build(&path);
    let cache = cache_of(1);
    let ((), seen) = reported(true, |p| {
        let photograph = cache.get(&path, p).unwrap();
        // Three reads of one tile each: the first, the one beside it, and
        // the first again.
        top_row(&photograph, 1, 0, TILE, p);
        top_row(&photograph, 1, 2 * TILE, 3 * TILE, p);
        top_row(&photograph, 1, 0, TILE, p);
    });
    assert_eq!(
        seen.note("photograph cache/tile misses"),
        Some(
            format!(
                "3 reads, 3 tiles and 0 coarse levels decoded (1 again), {} bytes",
                3 * 130 * 102 * 3
            )
            .as_str()
        )
    );
    let opened = seen
        .note("photograph cache/tile misses/open files")
        .expect("level 1's file was opened");
    assert!(opened.starts_with("3 file entries (2 again), "), "{opened}");
    assert_eq!(seen.note("photograph cache/kept tiles"), None);
}
