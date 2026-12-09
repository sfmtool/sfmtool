// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What an operation's reads of photographs cost, summed for a detailed run:
//! `specs/core/camera/photograph-cache.md` § "What an operation's reads cost".
//!
//! A kernel reads photographs thousands of times from inside parallel loops,
//! so a read opens no phase. Instead the operation's caller runs it under
//! [`report_photograph_reads`], which, for a detailed `Progress`, attaches a
//! [`PhotographReadTotals`] to it as its tally
//! ([`Progress::tallying`]). The render entry points and the photograph cache
//! find the totals on the `Progress` each read already takes and add to them,
//! and when the operation returns the sums are reported once, as phases that
//! have already run.
//!
//! The sums are atomic counts every thread adds to, the same cost as the
//! region pool's own counts of its reads. A `Progress` without the totals
//! costs each read one test of a null reference: no clock is read and nothing
//! is counted.
//!
//! The times are wall time on whichever thread read, summed: `std` reads no
//! per-thread CPU clock. With reads running on every thread at once the sums
//! exceed the operation's own wall time, by up to the thread count, and a
//! thread that the system took off its core mid-read counts the time it
//! waited.

use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::camera::tiled_photograph::TileKey;
use crate::progress::Progress;
use crate::progress_info;

/// A count and a time, each summed over every thread.
#[derive(Debug, Default)]
pub(crate) struct Sum {
    count: AtomicU64,
    nanos: AtomicU64,
}

impl Sum {
    /// Count one, with the time since `started`.
    pub(crate) fn add(&self, started: Instant) {
        self.count.fetch_add(1, Ordering::Relaxed);
        self.add_time(started);
    }

    /// Add the time since `started`, counting nothing.
    pub(crate) fn add_time(&self, started: Instant) {
        let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.nanos.fetch_add(nanos, Ordering::Relaxed);
    }

    pub(crate) fn count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }

    fn took(&self) -> Duration {
        Duration::from_nanos(self.nanos.load(Ordering::Relaxed))
    }
}

/// Something an operation decoded or opened, as it remembers it to tell a
/// second time from the first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Decoded {
    /// The photograph, decoded whole.
    Whole,
    /// One photograph tile, decoded from its level's file.
    Tile(TileKey),
    /// The coarsest stored level, decoded whole for the coarse tiles.
    CoarseLevel,
    /// A level's file entry: the bytes of a mip level file, or of a
    /// region-readable original, read and indexed.
    File(usize),
}

/// What one operation's reads of photographs cost.
///
/// Made by [`report_photograph_reads`] and carried by the operation's
/// [`Progress`]; the render entry points and the photograph cache add to it.
/// Each field is a sum over every thread that read.
#[derive(Debug, Default)]
pub struct PhotographReadTotals {
    // ---- The render entry points' reads, by how each reached its pixels ----
    /// Reads of the view-region pyramid a view kept, timed with their
    /// sampling.
    pub(crate) reused: Sum,
    /// Reads that assembled a view-region pyramid, timed with their sampling.
    pub(crate) assembled: Sum,
    /// The bytes of the pyramids those reads assembled.
    pub(crate) assembled_bytes: AtomicU64,
    /// Within `assembled`, the time assembling the regions from the
    /// photograph's tiles, the cache's time for them included.
    pub(crate) assembling: Sum,
    /// Reads on the tile path, timed with their sampling.
    pub(crate) on_tiles: Sum,

    // ---- The photograph cache ----
    /// Tile reads answered from the tiles the cache kept.
    pub(crate) kept: Sum,
    /// The tiles those reads were answered.
    pub(crate) kept_tiles: AtomicU64,
    /// Tile reads of an out-of-core photograph that found a tile not kept
    /// and decoded it from its files, timed from finding it missing to
    /// keeping what was decoded.
    pub(crate) misses: Sum,
    /// The photograph tiles above the coarsest stored level decoded for
    /// those reads.
    pub(crate) tiles_decoded: AtomicU64,
    /// The decodes of a coarsest stored level, each cutting every coarse
    /// tile.
    pub(crate) coarse_levels_decoded: AtomicU64,
    /// The pixel bytes of the tiles decoded for those reads.
    pub(crate) miss_bytes: AtomicU64,
    /// Of the tiles and coarse levels decoded, those this operation had
    /// decoded before.
    pub(crate) decoded_again: AtomicU64,
    /// File entries opened: a mip level file, or a region-readable
    /// original, read from disk, checked and indexed.
    pub(crate) files: Sum,
    /// The bytes those entries hold.
    pub(crate) file_bytes: AtomicU64,
    /// Of the file entries opened, those this operation had opened before.
    pub(crate) files_again: AtomicU64,
    /// The decodes of a tile's region or of a coarsest level from a file
    /// entry: the JPEG decode with its colour conversion.
    pub(crate) region_decodes: Sum,
    /// The time cutting decoded pixels into photograph tiles, the coarse
    /// levels' box filter included.
    pub(crate) tile_cuts: Sum,
    /// Photographs decoded whole, timed from the read of the file to the
    /// last tile cut.
    pub(crate) whole: Sum,
    /// The pixel bytes of those photographs' level 0.
    pub(crate) whole_bytes: AtomicU64,
    /// Of the photographs decoded whole, those this operation had decoded
    /// whole before.
    pub(crate) whole_again: AtomicU64,
    /// Within `whole`, the read of the file and its decode.
    pub(crate) whole_decoding: Sum,
    /// Within `whole`, cutting the decode into tiles of every level.
    pub(crate) whole_cutting: Sum,
    /// Waits on another caller's decode or build of the same photograph,
    /// or on another read's decode of a tile of it that a read misses.
    pub(crate) waits: Sum,

    /// What the operation has decoded or opened, by photograph.
    seen: Mutex<HashSet<(u64, Decoded)>>,
}

impl PhotographReadTotals {
    /// The totals `progress` carries, with the time now: `None`, with no
    /// clock read, when it carries none.
    pub(crate) fn start<'a>(progress: &Progress<'a>) -> Option<(&'a Self, Instant)> {
        let totals = progress.tally::<Self>()?;
        Some((totals, Instant::now()))
    }

    /// Count a tile read answered `tiles` tiles the cache kept, with the time
    /// since `started`.
    pub(crate) fn kept_read(&self, started: Instant, tiles: usize) {
        self.kept.add(started);
        self.kept_tiles.fetch_add(tiles as u64, Ordering::Relaxed);
    }

    /// Whether this operation decoded or opened `what` of the photograph at
    /// `path` before, remembering that it has now. Called once for each
    /// decode or open, which costs milliseconds, never for a read the cache
    /// answers.
    pub(crate) fn seen_before(&self, path: &Path, what: Decoded) -> bool {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        path.hash(&mut hasher);
        let key = (hasher.finish(), what);
        !self
            .seen
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key)
    }

    /// Whether nothing was read.
    fn is_empty(&self) -> bool {
        [
            &self.reused,
            &self.assembled,
            &self.on_tiles,
            &self.kept,
            &self.misses,
            &self.files,
            &self.whole,
            &self.waits,
        ]
        .iter()
        .all(|sum| sum.count() == 0)
    }

    /// Send the totals to `progress`: a message saying what they are, then
    /// `photograph reads` and `photograph cache`, each a phase that has
    /// already run with a phase inside it for each kind of read that
    /// happened. Nothing when nothing was read.
    pub fn report(&self, progress: &Progress<'_>) {
        if self.is_empty() {
            return;
        }
        progress_info!(
            progress,
            "the photograph reads and photograph cache times below are wall times summed over \
             every read on every worker thread, so together they can exceed the operation's own \
             time"
        );
        let load = |count: &AtomicU64| count.load(Ordering::Relaxed);
        let (reused, assembled, on_tiles) = (&self.reused, &self.assembled, &self.on_tiles);
        let reads = reused.count() + assembled.count() + on_tiles.count();
        if reads > 0 {
            progress.report_phase(
                "photograph reads",
                reused.took() + assembled.took() + on_tiles.took(),
                Some(format_args!("{}", counted(reads, "read"))),
                |inside| {
                    row(inside, "reused regions", reused, || {
                        counted(reused.count(), "read")
                    });
                    if assembled.count() > 0 {
                        inside.report_phase(
                            "assembled regions",
                            assembled.took(),
                            Some(format_args!(
                                "{}, {}",
                                counted(assembled.count(), "read"),
                                counted(load(&self.assembled_bytes), "byte")
                            )),
                            |inside| {
                                row(inside, "assemble", &self.assembling, || {
                                    counted(self.assembling.count(), "pyramid")
                                });
                            },
                        );
                    }
                    row(inside, "tile path", on_tiles, || {
                        counted(on_tiles.count(), "read")
                    });
                },
            );
        }
        let (kept, misses, whole, waits) = (&self.kept, &self.misses, &self.whole, &self.waits);
        let files = &self.files;
        if kept.count() + misses.count() + whole.count() + waits.count() + files.count() == 0 {
            return;
        }
        let again = |n: u64| match n {
            0 => String::new(),
            n => format!(" ({n} again)"),
        };
        // A file entry is opened inside a miss, so its time is inside the
        // miss's and is not added again. A miss that failed after opening
        // one is not counted as a miss, and its file entry still has its row.
        let cache_took = kept.took() + misses.took() + whole.took() + waits.took();
        progress.report_phase(
            "photograph cache",
            cache_took,
            Some(format_args!(
                "{}, {}",
                counted(kept.count() + misses.count(), "tile read"),
                counted(whole.count(), "whole decode")
            )),
            |inside| {
                row(inside, "kept tiles", kept, || {
                    format!(
                        "{}, {}",
                        counted(kept.count(), "read"),
                        counted(load(&self.kept_tiles), "tile")
                    )
                });
                if misses.count() + files.count() > 0 {
                    let decoded = load(&self.tiles_decoded);
                    let coarse = load(&self.coarse_levels_decoded);
                    inside.report_phase(
                        "tile misses",
                        misses.took(),
                        Some(format_args!(
                            "{}, {} and {} decoded{}, {}",
                            counted(misses.count(), "read"),
                            counted(decoded, "tile"),
                            counted(coarse, "coarse level"),
                            again(load(&self.decoded_again)),
                            counted(load(&self.miss_bytes), "byte")
                        )),
                        |inside| {
                            row(inside, "open files", files, || {
                                format!(
                                    "{}{}, {}",
                                    counted(files.count(), "file entry"),
                                    again(load(&self.files_again)),
                                    counted(load(&self.file_bytes), "byte")
                                )
                            });
                            row(inside, "decode", &self.region_decodes, || {
                                counted(self.region_decodes.count(), "decode")
                            });
                            row(inside, "cut tiles", &self.tile_cuts, || {
                                counted(self.tile_cuts.count(), "cut")
                            });
                        },
                    );
                }
                if whole.count() > 0 {
                    inside.report_phase(
                        "whole decodes",
                        whole.took(),
                        Some(format_args!(
                            "{}{}, {}",
                            counted(whole.count(), "photograph"),
                            again(load(&self.whole_again)),
                            counted(load(&self.whole_bytes), "byte")
                        )),
                        |inside| {
                            row(inside, "read and decode", &self.whole_decoding, || {
                                counted(self.whole_decoding.count(), "file")
                            });
                            row(inside, "cut tiles", &self.whole_cutting, || {
                                counted(self.whole_cutting.count(), "photograph")
                            });
                        },
                    );
                }
                row(inside, "waits on another decode", waits, || {
                    counted(waits.count(), "wait")
                });
            },
        );
    }
}

/// Report `sum` as the phase `name` with `note`, when it counted anything.
fn row(progress: &Progress<'_>, name: &str, sum: &Sum, note: impl FnOnce() -> String) {
    if sum.count() > 0 {
        progress.report_phase(name, sum.took(), Some(format_args!("{}", note())), |_| {});
    }
}

/// `n` of `unit`, in words: `"1 read"`, `"12 reads"`, `"2 file entries"`.
fn counted(n: u64, unit: &str) -> String {
    match (n, unit.strip_suffix('y')) {
        (1, _) => format!("1 {unit}"),
        (n, Some(stem)) => format!("{n} {stem}ies"),
        (n, None) => format!("{n} {unit}s"),
    }
}

/// Run `operation` and report what its reads of photographs cost.
///
/// Where `progress` is detailed and reports, `operation` is handed a
/// `Progress` that carries a [`PhotographReadTotals`], which every read made
/// with it, or with a `Progress` made from it, adds to, and when `operation`
/// returns, whatever it returns, the totals are reported through `progress`
/// ([`PhotographReadTotals::report`]). Otherwise, and where `progress`
/// already carries the totals of an enclosing call, `operation` is handed
/// `progress` itself, nothing is summed and nothing more is reported.
///
/// For whoever starts an operation: the Python bindings run every call under
/// it, and the viewer every background operation, so a kernel does not call
/// it for itself. A Rust caller that wants the totals of a kernel call wraps
/// the call:
///
/// ```no_run
/// use sfmtool_core::camera::report_photograph_reads;
/// use sfmtool_core::progress::Progress;
/// # fn refit(progress: &Progress<'_>) {}
/// # fn run(progress: &Progress<'_>) {
/// report_photograph_reads(progress, |progress| refit(progress));
/// # }
/// ```
pub fn report_photograph_reads<R>(
    progress: &Progress<'_>,
    operation: impl FnOnce(&Progress<'_>) -> R,
) -> R {
    let wanted = progress.is_detailed()
        && progress.wants(crate::progress::Level::Info)
        && progress.tally::<PhotographReadTotals>().is_none();
    if !wanted {
        return operation(progress);
    }
    let totals = PhotographReadTotals::default();
    let result = operation(&progress.tallying(&totals));
    totals.report(progress);
    result
}
