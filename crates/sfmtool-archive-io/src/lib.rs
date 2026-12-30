// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Shared ZIP + zstd container I/O for sfmtool's archive-based file formats.
//!
//! `.sift`, `.sfmr`, `.matches` and `.camrig` all use the same container
//! structure: a ZIP archive (STORE method) whose entries are zstandard-
//! compressed JSON metadata and binary columnar arrays, with per-section
//! XXH128 content hashes computed over the *uncompressed* bytes.
//!
//! Each format crate owns its own schema, validation rules and error type;
//! this crate owns only the container primitives they share, and the
//! `workspace` metadata object with the rule a reader finds that workspace by
//! ([`resolve_workspace_dir`]), and the rule an image name obeys
//! ([`validate_image_name`]), which the formats that store image names share,
//! with the image name order ([`compare_image_names`]) that every list of
//! image names sorted by name is in, and, for the two formats that store
//! cameras, the camera models and the rule their parameters obey
//! ([`check_camera_parameters`]) and the models whose stored form changed
//! ([`convert_former_camera`]), and the comparison of a file's version with the
//! versions a reader reads ([`check_read_version`]), and the opening of a file so
//! that every error of reading it names the file ([`with_archive`]).
//!
//! See `specs/formats/archive-container.md` for the container contract and
//! `specs/formats/archive-io-crate.md` for this crate's interface.

#[cfg(not(target_endian = "little"))]
compile_error!(
    "sfmtool-archive-io requires a little-endian target (binary arrays are stored as little-endian)"
);

use std::borrow::Cow;
use std::collections::HashMap;
use std::io::{Read, Seek, Write};

use ndarray::{ArrayBase, Data, Dimension};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::Xxh3;
use zip::write::SimpleFileOptions;
use zip::{ZipArchive, ZipWriter};

mod archive_file;
mod camera_model;
mod canonical_json;
mod image_name;
mod read_version;
mod sensor_pose;
mod stored_camera;
mod workspace;

pub use archive_file::{with_archive, with_file, ArchiveFileError};
pub use camera_model::{
    check_camera_parameters, CameraParameterError, FIXED_ARITY_CAMERA_MODELS, MIN_BSPLINE_COEFFS,
};
pub use canonical_json::canonical_json_bytes;
pub use image_name::{
    compare_image_names, file_number_span, image_name_order, image_name_parts, validate_image_name,
    validate_image_names, validate_unique_image_names, ImageNameParts,
};
pub use read_version::{
    check_read_version, unsupported_version_message, version_no_longer_read_message,
    version_no_longer_read_reason, VersionRefusal,
};
pub use sensor_pose::{validate_sensor_quaternions, validate_sensor_translations};
pub use stored_camera::{convert_former_camera, validate_stored_cameras};
pub use workspace::{find_workspace_for_path, resolve_workspace_dir, WORKSPACE_MARKER};

/// Workspace contents configuration embedded in archive metadata.
///
/// This mirrors the feature-extraction fields in `.sfm-workspace.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceContents {
    pub feature_tool: String,
    pub feature_type: String,
    pub feature_options: serde_json::Value,
    pub feature_prefix_dir: String,
}

/// Workspace metadata embedded in an archive's top-level metadata.
///
/// The paths identify the workspace for relocatability, while [`WorkspaceContents`]
/// records the feature extraction configuration used there.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceMetadata {
    pub absolute_path: String,
    pub relative_path: String,
    pub contents: WorkspaceContents,
}

/// Accumulates a whole-file XXH128 digest from ordered section digests.
///
/// Each section digest contributes its 16 big-endian bytes. Formats decide
/// which sections exist and the order in which they are pushed.
#[derive(Default)]
pub struct SectionDigests {
    hasher: Xxh3,
}

impl SectionDigests {
    /// Start an empty content-hash accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append an already-computed section digest.
    pub fn push(&mut self, digest: u128) {
        self.hasher.update(&digest.to_be_bytes());
    }

    /// Hash an entry's uncompressed bytes and append its digest as a section.
    pub fn push_bytes(&mut self, bytes: &[u8]) {
        self.push(xxhash_rust::xxh3::xxh3_128(bytes));
    }

    /// Return the whole-file digest.
    pub fn finish(self) -> u128 {
        self.hasher.digest128()
    }
}

/// Errors that can occur during archive I/O operations.
///
/// Each format crate converts this into its own public error type, so callers
/// of `read_sfmr` / `write_matches` / … never see it directly.
#[derive(thiserror::Error, Debug)]
pub enum ArchiveIoError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("ZIP error: {0}")]
    Zip(#[from] zip::result::ZipError),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Invalid format: {0}")]
    InvalidFormat(String),

    #[error("Shape mismatch: {0}")]
    ShapeMismatch(String),
}

/// Implement `From<ArchiveIoError>` for a format crate's error enum.
///
/// The enum must have variants `Io(std::io::Error)`, `Zip(ZipError)`,
/// `Json(serde_json::Error)`, `InvalidFormat(String)` and
/// `ShapeMismatch(String)`; each [`ArchiveIoError`] variant becomes the one of
/// the same name. The five format crates share this one conversion so their
/// error enums keep the same variants with the same meaning.
///
/// ```
/// #[derive(Debug)]
/// pub enum MyFormatError {
///     Io(std::io::Error),
///     Zip(zip::result::ZipError),
///     Json(serde_json::Error),
///     InvalidFormat(String),
///     ShapeMismatch(String),
/// }
/// sfmtool_archive_io::impl_from_archive_io_error!(MyFormatError);
///
/// let e: MyFormatError = sfmtool_archive_io::ArchiveIoError::InvalidFormat("x".into()).into();
/// assert!(matches!(e, MyFormatError::InvalidFormat(s) if s == "x"));
/// ```
#[macro_export]
macro_rules! impl_from_archive_io_error {
    ($error:ty) => {
        impl ::core::convert::From<$crate::ArchiveIoError> for $error {
            fn from(e: $crate::ArchiveIoError) -> Self {
                match e {
                    $crate::ArchiveIoError::Io(e) => Self::Io(e),
                    $crate::ArchiveIoError::Zip(e) => Self::Zip(e),
                    $crate::ArchiveIoError::Json(e) => Self::Json(e),
                    $crate::ArchiveIoError::InvalidFormat(s) => Self::InvalidFormat(s),
                    $crate::ArchiveIoError::ShapeMismatch(s) => Self::ShapeMismatch(s),
                }
            }
        }
    };
}

// ── Reading ─────────────────────────────────────────────────────────────

/// Decompress a zstandard-compressed entry from a ZIP archive,
/// returning the raw decompressed bytes.
pub fn read_zst_entry<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    name: &str,
) -> Result<Vec<u8>, ArchiveIoError> {
    read_zst_entry_of_size(archive, name, None)
}

/// [`read_zst_entry`], told how many bytes the caller's metadata says the
/// entry expands to, so the decompressor can fill one buffer of that size.
fn read_zst_entry_of_size<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    name: &str,
    expected_bytes: Option<usize>,
) -> Result<Vec<u8>, ArchiveIoError> {
    // Entries are stored, so the stored size is what is read.
    let directory_start = archive.central_directory_start();
    let mut entry = archive.by_name(name)?;
    let mut compressed = stored_buffer(entry.compressed_size(), directory_start);
    entry.read_to_end(&mut compressed)?;
    decode_zst(name, &compressed, expected_bytes)
}

/// An empty buffer for an entry's stored bytes, reserved at its recorded
/// `stored_size` capped at `directory_start`, the offset of the ZIP's central
/// directory, which every entry lies before. A reservation that cannot be made
/// is skipped, leaving `read_to_end` to grow the buffer.
fn stored_buffer(stored_size: u64, directory_start: u64) -> Vec<u8> {
    let mut buffer = Vec::new();
    let stored = usize::try_from(stored_size.min(directory_start)).unwrap_or(0);
    let _ = buffer.try_reserve_exact(stored);
    buffer
}

/// The most bytes one byte of zstd data can expand to.
///
/// A zstd block expands to at most 128 KiB, and the smallest block that does
/// is an RLE block: a 3-byte header and the 1 byte it repeats. So no input of
/// `n` bytes, however many frames it holds, expands to more than
/// `n * 128 KiB / 4` bytes, and a frame header that claims more is lying.
const MAX_ZSTD_EXPANSION: usize = 128 * 1024 / 4;

/// The magic number that opens a zstd frame, as opposed to a skippable frame.
const ZSTD_FRAME_MAGIC: u32 = 0xFD2F_B528;

/// Refuse the stored bytes of the `.zst` entry `name` unless they are exactly
/// one zstd frame, with no skippable frame and nothing after it.
///
/// Bytes whose first frame does not parse are not refused here: decoding them
/// fails and names the entry, so they keep that error. A format crate that
/// decodes a `.zst` entry itself, rather than through this crate's readers,
/// calls this on the entry's stored bytes first.
///
/// See `specs/formats/archive-container.md` § "An entry is zstandard frames,
/// and its suffix says how many".
pub fn check_one_zst_frame(name: &str, stored: &[u8]) -> Result<(), ArchiveIoError> {
    if one_frame_or_unparsed(stored) {
        return Ok(());
    }
    Err(ArchiveIoError::InvalidFormat(format!(
        "{name} is not one zstd frame: a .zst entry holds exactly one frame and nothing else"
    )))
}

/// Refuse the stored bytes of one block of a `.frames` entry, named by
/// `block` (for example `descriptor block 3`), unless they are exactly one
/// zstd frame, with no skippable frame and nothing after it.
///
/// A `.frames` entry holds one frame per block, and its offsets give each
/// block's byte range; this checks one such range. Bytes whose first frame
/// does not parse are not refused here, as for [`check_one_zst_frame`]: the
/// decoder's error names the block. A format crate calls this on a block's
/// bytes before decoding them.
///
/// See `specs/formats/archive-container.md` § "An entry is zstandard frames,
/// and its suffix says how many".
pub fn check_one_block_frame(block: &str, stored: &[u8]) -> Result<(), ArchiveIoError> {
    if one_frame_or_unparsed(stored) {
        return Ok(());
    }
    Err(ArchiveIoError::InvalidFormat(format!(
        "{block} is not one zstd frame: a block of a .frames entry is exactly one frame and nothing else"
    )))
}

/// Whether `stored` is exactly one zstd frame, or its first frame does not
/// parse, which is left to the decoder to report.
fn one_frame_or_unparsed(stored: &[u8]) -> bool {
    let Ok(frame_len) = zstd::zstd_safe::find_frame_compressed_size(stored) else {
        return true;
    };
    let magic = stored.first_chunk::<4>().map(|m| u32::from_le_bytes(*m));
    magic == Some(ZSTD_FRAME_MAGIC) && frame_len == stored.len()
}

/// Expand one entry's stored zstd frames, naming the entry in the error.
///
/// When [`one_call_size`] gives a size, the frames are decompressed in one
/// call into a buffer of that size, and the result is kept only if it is
/// exactly that long. Otherwise, and whenever that one call fails, the entry
/// is decoded as a stream into a growing buffer ([`decode_zst_stream`]), which
/// returns the same bytes and is the path every error is reported from. A
/// size that lies therefore costs at most one reservation, bounded as
/// [`one_call_size`] says, and changes no result and no error.
fn decode_zst(
    name: &str,
    compressed: &[u8],
    expected_bytes: Option<usize>,
) -> Result<Vec<u8>, ArchiveIoError> {
    check_one_zst_frame(name, compressed)?;
    if let Some(bytes) = decode_zst_one_call(compressed, expected_bytes) {
        return Ok(bytes);
    }
    decode_zst_stream(name, compressed)
}

/// The size [`decode_zst`] decompresses into in one call, or `None` to decode
/// as a stream.
///
/// It is the sum of the sizes the frame headers record, taken only when there
/// is at least one stored byte, every frame records a size and needs a window
/// the stream decoder accepts ([`MAX_STREAM_WINDOW_SIZE`]), the total is at
/// most [`MAX_ZSTD_EXPANSION`] times the stored size, and it equals
/// `expected_bytes`, the size the caller's metadata gives, where the caller
/// passes one.
fn one_call_size(compressed: &[u8], expected_bytes: Option<usize>) -> Option<usize> {
    // No bytes are no frame, which the stream path reports as an error.
    if compressed.is_empty() {
        return None;
    }
    // `None` when a frame records no size or the input is not a clean
    // sequence of frames.
    let recorded = zstd::bulk::Decompressor::upper_bound(compressed)?;
    if !windows_fit_the_stream_decoder(compressed) {
        return None;
    }
    let plausible = recorded <= compressed.len().saturating_mul(MAX_ZSTD_EXPANSION);
    let as_expected = expected_bytes.is_none_or(|expected| expected == recorded);
    (plausible && as_expected).then_some(recorded)
}

/// The largest window the stream decoder accepts: zstd's
/// `ZSTD_MAXWINDOWSIZE_DEFAULT`, `2^ZSTD_WINDOWLOG_LIMIT_DEFAULT + 1` with a
/// window log limit of 27. Neither constant is exposed without zstd's
/// experimental API. A frame needing a larger window is an error on the stream
/// path ("Frame requires too much memory for decoding"), so it is left to that
/// path even though the one-call decoder would expand it.
const MAX_STREAM_WINDOW_SIZE: u64 = (1 << 27) + 1;

/// Whether every frame of `compressed` needs a window the stream decoder
/// accepts. `false` for anything that is not a clean sequence of zstd and
/// skippable frames, which then goes to the stream path to be reported.
///
/// The window size is read from each frame header as the zstd format
/// specification gives it: a single-segment frame's window is its content
/// size, and any other frame's comes from its window descriptor byte, the one
/// after the frame header descriptor (exponent in the high 5 bits, mantissa in
/// the low 3).
fn windows_fit_the_stream_decoder(mut compressed: &[u8]) -> bool {
    const SKIPPABLE_MAGIC_MASK: u32 = 0xFFFF_FFF0;
    const SKIPPABLE_MAGIC: u32 = 0x184D_2A50;
    while !compressed.is_empty() {
        let Some(magic) = compressed
            .first_chunk::<4>()
            .map(|m| u32::from_le_bytes(*m))
        else {
            return false;
        };
        if magic & SKIPPABLE_MAGIC_MASK != SKIPPABLE_MAGIC {
            if magic != ZSTD_FRAME_MAGIC {
                return false;
            }
            let Some(&descriptor) = compressed.get(4) else {
                return false;
            };
            let window = if descriptor & 0x20 != 0 {
                match zstd::zstd_safe::get_frame_content_size(compressed) {
                    Ok(Some(size)) => size,
                    _ => return false,
                }
            } else {
                let Some(&window_descriptor) = compressed.get(5) else {
                    return false;
                };
                let window_log = 10 + u32::from(window_descriptor >> 3);
                let base = 1u64 << window_log;
                base + (base / 8) * u64::from(window_descriptor & 7)
            };
            if window > MAX_STREAM_WINDOW_SIZE {
                return false;
            }
        }
        let Ok(frame_len) = zstd::zstd_safe::find_frame_compressed_size(compressed) else {
            return false;
        };
        let Some(rest) = compressed.get(frame_len..) else {
            return false;
        };
        compressed = rest;
    }
    true
}

/// The one-call path of [`decode_zst`], or `None` when it does not apply or
/// does not succeed.
fn decode_zst_one_call(compressed: &[u8], expected_bytes: Option<usize>) -> Option<Vec<u8>> {
    let size = one_call_size(compressed, expected_bytes)?;
    let mut out = Vec::new();
    out.try_reserve_exact(size).ok()?;
    let mut decompressor = zstd::bulk::Decompressor::new().ok()?;
    let written = decompressor
        .decompress_to_buffer(compressed, &mut out)
        .ok()?;
    (written == size && out.len() == size).then_some(out)
}

/// The stream path of [`decode_zst`]: decode into a buffer that grows as
/// the frames expand.
fn decode_zst_stream(name: &str, compressed: &[u8]) -> Result<Vec<u8>, ArchiveIoError> {
    let mut decompressed = Vec::new();
    zstd::stream::copy_decode(compressed, &mut decompressed)
        .map_err(|e| decompression_error(name, &e))?;
    Ok(decompressed)
}

/// The error for the entry `name` when zstd fails to decode it with `e`.
///
/// Memory running out says nothing about the file, so it is an
/// [`ArchiveIoError::Io`] of kind
/// [`OutOfMemory`](std::io::ErrorKind::OutOfMemory), the kind the zstd crate
/// gives for it. Any other failure is of the stored bytes, and is an
/// [`ArchiveIoError::InvalidFormat`].
fn decompression_error(name: &str, e: &std::io::Error) -> ArchiveIoError {
    let message = format!("zstd decompression failed for {name}: {e}");
    if e.kind() == std::io::ErrorKind::OutOfMemory {
        ArchiveIoError::Io(std::io::Error::new(e.kind(), message))
    } else {
        ArchiveIoError::InvalidFormat(message)
    }
}

/// Read and parse a zstandard-compressed JSON entry from a ZIP archive.
pub fn read_json_entry<R: Read + Seek, T: serde::de::DeserializeOwned>(
    archive: &mut ZipArchive<R>,
    name: &str,
) -> Result<T, ArchiveIoError> {
    let bytes = read_zst_entry(archive, name)?;
    serde_json::from_slice(&bytes).map_err(|e| e.into())
}

/// Read a binary array from a zstandard-compressed ZIP entry.
///
/// Validates that the decompressed size matches `expected_len * size_of::<T>()`.
pub fn read_binary_array<R: Read + Seek, T: bytemuck::Pod>(
    archive: &mut ZipArchive<R>,
    name: &str,
    expected_len: usize,
) -> Result<Vec<T>, ArchiveIoError> {
    let expected_bytes = expected_len.checked_mul(std::mem::size_of::<T>());
    let bytes = read_zst_entry_of_size(archive, name, expected_bytes)?;
    bytes_to_array(name, &bytes, expected_len)
}

/// Validate a decompressed entry's length and reinterpret it as `T` values.
///
/// The length check is the format's shape check, so it names the entry; both
/// [`read_binary_array`] and [`DecodedEntries::binary_array`] route through
/// here so the two paths cannot drift on either the check or the message.
fn bytes_to_array<T: bytemuck::Pod>(
    name: &str,
    bytes: &[u8],
    expected_len: usize,
) -> Result<Vec<T>, ArchiveIoError> {
    let Some(expected_bytes) = expected_len.checked_mul(std::mem::size_of::<T>()) else {
        return Err(ArchiveIoError::ShapeMismatch(format!(
            "{name}: expected {expected_len} elements, more bytes than fit in memory, got {} bytes",
            bytes.len()
        )));
    };
    if bytes.len() != expected_bytes {
        return Err(ArchiveIoError::ShapeMismatch(format!(
            "{name}: expected {expected_bytes} bytes ({expected_len} elements), got {} bytes",
            bytes.len()
        )));
    }
    Ok(cast_or_copy(bytes, expected_len))
}

/// Reinterpret `bytes` as `expected_len` values of `T`, copying once.
///
/// Fast path: when the buffer is already aligned for `T` (the common case,
/// since the allocator over-aligns sizeable allocations), borrow it and copy
/// once via `to_vec` — exactly what the original code did. Only when the buffer
/// lands on an address `cast_slice` would reject (which used to panic) do we
/// route through a freshly aligned `Vec<T>`.
///
/// Split out from [`read_binary_array`] so the misaligned branch is reachable
/// from a test: the alignment of a decompressed `Vec<u8>` is the allocator's
/// choice, so driving that branch through the archive path is not possible.
///
/// `bytes.len()` must equal `expected_len * size_of::<T>()`; callers check that
/// first so they can attach the entry name to the error.
fn cast_or_copy<T: bytemuck::Pod>(bytes: &[u8], expected_len: usize) -> Vec<T> {
    debug_assert_eq!(bytes.len(), expected_len * std::mem::size_of::<T>());
    if bytes.is_empty() {
        return Vec::new();
    }
    match bytemuck::try_cast_slice::<u8, T>(bytes) {
        Ok(slice) => slice.to_vec(),
        Err(_) => {
            let mut out: Vec<T> = vec![T::zeroed(); expected_len];
            bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(bytes);
            out
        }
    }
}

/// Read uint128 hashes (16 bytes each) from a zstandard-compressed entry.
pub fn read_uint128_array<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    name: &str,
    count: usize,
) -> Result<Vec<[u8; 16]>, ArchiveIoError> {
    let bytes = read_zst_entry_of_size(archive, name, count.checked_mul(16))?;
    bytes_to_uint128(name, &bytes, count)
}

/// [`bytes_to_array`] for the raw 16-byte digest columns.
fn bytes_to_uint128(
    name: &str,
    bytes: &[u8],
    count: usize,
) -> Result<Vec<[u8; 16]>, ArchiveIoError> {
    let Some(expected) = count.checked_mul(16) else {
        return Err(ArchiveIoError::ShapeMismatch(format!(
            "{name}: expected {count} hashes, more bytes than fit in memory, got {} bytes",
            bytes.len()
        )));
    };
    if bytes.len() != expected {
        return Err(ArchiveIoError::ShapeMismatch(format!(
            "{name}: expected {expected} bytes ({count} hashes), got {} bytes",
            bytes.len()
        )));
    }
    let mut hashes = Vec::with_capacity(count);
    for chunk in bytes.as_chunks::<16>().0 {
        let mut hash = [0u8; 16];
        hash.copy_from_slice(chunk);
        hashes.push(hash);
    }
    Ok(hashes)
}

// ── Whole-archive reading ───────────────────────────────────────────────

/// Every entry of one archive, decompressed and held by name.
///
/// A format crate whose read path consumes most of a file builds one of these
/// instead of reaching for the entry-at-a-time readers, then asks it for the
/// entries its metadata says are there. The typed accessors mirror
/// [`read_json_entry`], [`read_binary_array`] and [`read_uint128_array`] and
/// share their validation, so a caller reading through here gets the same
/// values and the same errors — including an [`ArchiveIoError::Zip`]
/// `FileNotFound` for an entry the archive does not hold.
///
/// See `specs/formats/archive-io-crate.md` § "Reading a whole archive".
pub struct DecodedEntries {
    entries: HashMap<String, Vec<u8>>,
}

// Hand-written rather than derived: the payloads are whole decompressed
// columns, so the derived form would print megabytes.
impl std::fmt::Debug for DecodedEntries {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let bytes: usize = self.entries.values().map(Vec::len).sum();
        f.debug_struct("DecodedEntries")
            .field("entries", &self.entries.len())
            .field("decompressed_bytes", &bytes)
            .finish()
    }
}

impl DecodedEntries {
    /// Read and decompress every entry of `archive`.
    ///
    /// One sequential pass collects each entry's stored bytes; the zstd frames
    /// are then expanded in parallel, which is the point of the type.
    pub fn read_all<R: Read + Seek>(archive: &mut ZipArchive<R>) -> Result<Self, ArchiveIoError> {
        Self::read_where(archive, |_| true)
    }

    /// Read and decompress the entries of `archive` whose names `keep`
    /// accepts, as [`Self::read_all`] reads every entry.
    ///
    /// An entry `keep` refuses is neither decompressed nor held, so it cannot
    /// fail the read: a format crate passes the names its format defines, and
    /// an entry with any other name is as if absent.
    pub fn read_where<R: Read + Seek>(
        archive: &mut ZipArchive<R>,
        keep: impl Fn(&str) -> bool,
    ) -> Result<Self, ArchiveIoError> {
        let directory_start = archive.central_directory_start();
        let mut stored: Vec<(String, Vec<u8>)> = Vec::with_capacity(archive.len());
        for index in 0..archive.len() {
            let mut entry = archive.by_index(index)?;
            if entry.is_dir() {
                continue;
            }
            let name = entry.name()?.into_owned();
            if !keep(&name) {
                continue;
            }
            // STORE method throughout, so the stored size is what we read.
            let mut compressed = stored_buffer(entry.compressed_size(), directory_start);
            entry.read_to_end(&mut compressed)?;
            stored.push((name, compressed));
        }

        let decoded: Vec<Result<Vec<u8>, ArchiveIoError>> = stored
            .par_iter()
            .map(|(name, compressed)| decode_zst(name, compressed, None))
            .collect();

        // Reassembled in archive order, so an archive with several unreadable
        // entries always reports the same one rather than whichever thread
        // finished first.
        let mut entries = HashMap::with_capacity(stored.len());
        for ((name, _), bytes) in stored.into_iter().zip(decoded) {
            entries.insert(name, bytes?);
        }
        Ok(Self { entries })
    }

    /// The name of every entry read, in no particular order. For a format
    /// whose optional entries are identified by a name prefix.
    pub fn names(&self) -> impl Iterator<Item = &str> + Clone {
        self.entries.keys().map(String::as_str)
    }

    /// The decompressed bytes of `name`.
    pub fn zst_entry(&self, name: &str) -> Result<&[u8], ArchiveIoError> {
        self.entries
            .get(name)
            .map(Vec::as_slice)
            .ok_or(ArchiveIoError::Zip(zip::result::ZipError::FileNotFound))
    }

    /// [`read_json_entry`] against an already-decompressed entry.
    pub fn json_entry<T: serde::de::DeserializeOwned>(
        &self,
        name: &str,
    ) -> Result<T, ArchiveIoError> {
        serde_json::from_slice(self.zst_entry(name)?).map_err(|e| e.into())
    }

    /// [`read_binary_array`] against an already-decompressed entry.
    pub fn binary_array<T: bytemuck::Pod>(
        &self,
        name: &str,
        expected_len: usize,
    ) -> Result<Vec<T>, ArchiveIoError> {
        bytes_to_array(name, self.zst_entry(name)?, expected_len)
    }

    /// [`read_uint128_array`] against an already-decompressed entry.
    pub fn uint128_array(&self, name: &str, count: usize) -> Result<Vec<[u8; 16]>, ArchiveIoError> {
        bytes_to_uint128(name, self.zst_entry(name)?, count)
    }
}

// ── Raw buffer reinterpretation ─────────────────────────────────────────

/// Reinterpret a freshly decompressed byte buffer as `u32` values.
///
/// [`read_zst_entry`] returns a `Vec<u8>` whose start address is only
/// guaranteed to be 1-aligned, so `bytemuck::cast_slice::<u8, u32>` panics when
/// the buffer is not 4-aligned. Borrow the buffer directly when it is already
/// aligned (the common case, no copy), and fall back to copying through a
/// freshly aligned `Vec<u32>` only when it is not. Any trailing bytes that do
/// not form a whole `u32` (truncated/corrupt entry) are dropped; structural
/// checks downstream then catch the mismatch.
///
/// Used by the verifiers, which validate straight from the raw bytes they
/// hashed rather than re-reading through [`read_binary_array`].
pub fn raw_to_u32(raw: &[u8]) -> Cow<'_, [u32]> {
    let size = std::mem::size_of::<u32>();
    let n = raw.len() / size;
    let trimmed = &raw[..n * size];
    match bytemuck::try_cast_slice::<u8, u32>(trimmed) {
        Ok(slice) => Cow::Borrowed(slice),
        Err(_) => {
            let mut out = vec![0u32; n];
            bytemuck::cast_slice_mut::<u32, u8>(&mut out).copy_from_slice(trimmed);
            Cow::Owned(out)
        }
    }
}

/// [`raw_to_u32`] for `f32` entries (4-byte alignment fallback included).
pub fn raw_to_f32(raw: &[u8]) -> Cow<'_, [f32]> {
    let size = std::mem::size_of::<f32>();
    let n = raw.len() / size;
    let trimmed = &raw[..n * size];
    match bytemuck::try_cast_slice::<u8, f32>(trimmed) {
        Ok(slice) => Cow::Borrowed(slice),
        Err(_) => {
            let mut out = vec![0f32; n];
            bytemuck::cast_slice_mut::<f32, u8>(&mut out).copy_from_slice(trimmed);
            Cow::Owned(out)
        }
    }
}

/// [`raw_to_u32`] for `f64` entries (8-byte alignment fallback included).
pub fn raw_to_f64(raw: &[u8]) -> Cow<'_, [f64]> {
    let size = std::mem::size_of::<f64>();
    let n = raw.len() / size;
    let trimmed = &raw[..n * size];
    match bytemuck::try_cast_slice::<u8, f64>(trimmed) {
        Ok(slice) => Cow::Borrowed(slice),
        Err(_) => {
            let mut out = vec![0f64; n];
            bytemuck::cast_slice_mut::<f64, u8>(&mut out).copy_from_slice(trimmed);
            Cow::Owned(out)
        }
    }
}

// ── Arrays in row-major order ───────────────────────────────────────────

/// The elements of `array` in row-major (C) order, the order a binary entry
/// stores them in.
///
/// Borrowed when `array` is in standard layout, and copied only when it is
/// not: a Fortran-order array (for example from `reversed_axes()`), one with a
/// negative stride, or a strided view. A writer reads a caller's array through
/// this rather than `as_slice().unwrap()`, which panics on those layouts.
pub fn row_major_elements<A, S, D>(array: &ArrayBase<S, D>) -> Cow<'_, [A]>
where
    A: Clone,
    S: Data<Elem = A>,
    D: Dimension,
{
    match array.as_slice() {
        Some(elements) => Cow::Borrowed(elements),
        None => Cow::Owned(array.iter().cloned().collect()),
    }
}

/// The bytes of `array`'s elements in row-major (C) order: what a binary
/// entry of it stores, and what a section hash is taken over.
///
/// [`row_major_elements`] as bytes, borrowed and copied on the same terms.
pub fn row_major_bytes<A, S, D>(array: &ArrayBase<S, D>) -> Cow<'_, [u8]>
where
    A: bytemuck::NoUninit,
    S: Data<Elem = A>,
    D: Dimension,
{
    match array.as_slice() {
        Some(elements) => Cow::Borrowed(bytemuck::cast_slice(elements)),
        None => {
            let mut bytes = Vec::with_capacity(std::mem::size_of::<A>() * array.len());
            for element in array.iter() {
                bytes.extend_from_slice(bytemuck::bytes_of(element));
            }
            Cow::Owned(bytes)
        }
    }
}

// ── Writing ─────────────────────────────────────────────────────────────

/// Compress bytes with zstandard at the given level.
///
/// Any bytes can be compressed, so a failure, such as memory running out, is
/// an [`ArchiveIoError::Io`] of the kind the zstd crate gives.
pub fn zstd_compress(data: &[u8], level: i32) -> Result<Vec<u8>, ArchiveIoError> {
    zstd::bulk::compress(data, level).map_err(|e| compression_error(&e))
}

/// The error for a compression that fails with `e`: its kind, and its message
/// after what failed.
fn compression_error(e: &std::io::Error) -> ArchiveIoError {
    ArchiveIoError::Io(std::io::Error::new(
        e.kind(),
        format!("zstd compression failed: {e}"),
    ))
}

/// The uncompressed bytes of a JSON entry: what gets stored, and what a
/// section hash is taken over.
///
/// The one serialization rule for a JSON entry, so a consumer that only wants
/// the bytes -- a hash computed without building an archive -- takes exactly
/// the bytes [`write_json_entry`] would store, rather than a second spelling of
/// the same thing that could drift from it. The bytes are
/// [`canonical_json_bytes`]'s: compact, with every map's keys sorted, so they
/// do not depend on the order in which a map holds its keys.
pub fn json_entry_bytes(value: &impl serde::Serialize) -> Result<Vec<u8>, ArchiveIoError> {
    Ok(canonical_json_bytes(value)?)
}

/// Write a zstandard-compressed JSON entry to a ZIP archive.
///
/// Returns the uncompressed JSON bytes (for hashing). Unlike the binary
/// entries, these bytes are freshly serialized here and the caller has no
/// other handle on them, so returning them costs nothing.
pub fn write_json_entry<W: Write + Seek>(
    zip: &mut ZipWriter<W>,
    name: &str,
    value: &impl serde::Serialize,
    zstd_level: i32,
) -> Result<Vec<u8>, ArchiveIoError> {
    let json_bytes = json_entry_bytes(value)?;
    let compressed = zstd_compress(&json_bytes, zstd_level)?;
    let options = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    zip.start_file(name, options)?;
    zip.write_all(&compressed)?;
    Ok(json_bytes)
}

/// Write a zstandard-compressed binary entry to a ZIP archive.
///
/// The caller already owns `data` and can hash it directly, so nothing is
/// returned — this avoids cloning large binary buffers (whole uncompressed
/// columns: positions, tracks, thumbnails, patch bitmaps).
///
/// Callers folding the entry into a rolling section hash should prefer
/// [`write_binary_entry_hashed`].
pub fn write_binary_entry<W: Write + Seek>(
    zip: &mut ZipWriter<W>,
    name: &str,
    data: &[u8],
    zstd_level: i32,
) -> Result<(), ArchiveIoError> {
    let compressed = zstd_compress(data, zstd_level)?;
    let options = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    zip.start_file(name, options)?;
    zip.write_all(&compressed)?;
    Ok(())
}

/// [`write_binary_entry`], folding the uncompressed bytes into `hasher`.
///
/// Section hashes are computed over the uncompressed bytes of each entry in
/// the order they are written, so writing and hashing belong together: keeping
/// them in one call makes it impossible to write an entry and forget to hash
/// it, or to hash in an order that does not match the write order.
pub fn write_binary_entry_hashed<W: Write + Seek>(
    zip: &mut ZipWriter<W>,
    name: &str,
    data: &[u8],
    zstd_level: i32,
    hasher: &mut Xxh3,
) -> Result<(), ArchiveIoError> {
    write_binary_entry(zip, name, data, zstd_level)?;
    hasher.update(data);
    Ok(())
}

// ── Atomic writes ───────────────────────────────────────────────────────

/// Distinguishes the temporary files of concurrent writers within one process.
///
/// The process id separates processes and this separates threads, so two writers
/// aiming at one path never stream into the same temporary file. Neither is a
/// claim of uniqueness against a hostile filesystem; both together are enough
/// that an ordinary concurrent write does not corrupt another's.
static TEMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Write `path` through a temporary file, so the target is either the previous
/// content or the new content and never a prefix of the new one.
///
/// `write` streams the whole file into the handle it is given. On success the
/// handle is flushed and `sync_all`ed, and only then renamed over `path`. On any
/// failure, including a panic unwinding out of `write`, the temporary file is
/// removed and `path` is left exactly as it was.
///
/// This matters most where a writer's target is also its only copy of what it is
/// replacing. A viewer saving an edited reconstruction over the file it loaded
/// from would, with a plain `File::create`, truncate that file at the moment it
/// opened it: a failure anywhere in the write then leaves a partial archive
/// where the original was, and the original is gone.
///
/// The temporary file is `<file name>.tmp<hex>` **in the target's own
/// directory**, which is what makes the last step a rename rather than a copy: a
/// temp file elsewhere could be on another filesystem, where `rename` fails and
/// any fallback is a copy that is not atomic.
///
/// A missing parent directory is an error, exactly as it is for a direct write.
/// Whether to create one is a decision about what a path means, which belongs to
/// the caller: some of these writers create the parent and some deliberately do
/// not, and a helper that always created it would silently change what a bad
/// path does.
///
/// `rename` replaces an existing target on both Unix and Windows.
pub fn write_atomically<T, E, F>(path: &std::path::Path, write: F) -> Result<T, E>
where
    F: FnOnce(&mut std::fs::File) -> Result<T, E>,
    E: From<std::io::Error>,
{
    let parent = path.parent().unwrap_or(std::path::Path::new("."));
    let parent = if parent.as_os_str().is_empty() {
        std::path::Path::new(".")
    } else {
        parent
    };
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "out".to_string());
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let counter = TEMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let temp = parent.join(format!(
        "{name}.tmp{:08x}{:08x}{:08x}",
        std::process::id(),
        counter,
        nanos
    ));

    // From here every exit removes the temporary file. The guard does it on an
    // unwind as well, so a panic in `write` does not leave one behind either.
    struct Remove<'a>(&'a std::path::Path, bool);
    impl Drop for Remove<'_> {
        fn drop(&mut self) {
            if self.1 {
                let _ = std::fs::remove_file(self.0);
            }
        }
    }
    let mut guard = Remove(&temp, true);

    let value = {
        let mut file = std::fs::File::create(&temp)?;
        let value = write(&mut file)?;
        // Flush this handle, then ask the filesystem to make the bytes durable,
        // before anything makes the temporary file visible as the target.
        file.flush()?;
        file.sync_all()?;
        value
    };

    std::fs::rename(&temp, path)?;
    // The rename consumed it, so there is nothing left to remove.
    guard.1 = false;
    Ok(value)
}

// ── Entry names ─────────────────────────────────────────────────────────

/// The stem of an entry name: its path up to and including the first `.` of
/// its last component, the same whatever counts and dtype the name carries
/// (`tracks/point_indexes.` for `tracks/point_indexes.812.uint32.zst`), or
/// the whole name when its last component has no `.`.
pub fn entry_stem(name: &str) -> &str {
    let leaf_start = name.rfind('/').map_or(0, |i| i + 1);
    match name[leaf_start..].find('.') {
        Some(dot) => &name[..leaf_start + dot + 1],
        None => name,
    }
}

/// Each of `names` that has the [stem](entry_stem) of one of `expected` but
/// is not that name, paired with the expected name, in the order of `names`.
///
/// A format that holds at most one entry of each stem, under the name its
/// metadata gives, passes the names it expects and every name in the archive;
/// a name returned here is a second entry of a stem, or the only one under
/// another count, shape or dtype. Only names are compared, so no entry is
/// decompressed. A name whose stem no expected name has is not returned.
pub fn misnamed_entries<'n, 'e>(
    expected: &'e [String],
    names: impl IntoIterator<Item = &'n str>,
) -> Vec<(&'n str, &'e str)> {
    let by_stem: HashMap<&str, &str> = expected
        .iter()
        .map(|e| (entry_stem(e), e.as_str()))
        .collect();
    names
        .into_iter()
        .filter_map(|name| {
            by_stem
                .get(entry_stem(name))
                .filter(|&&e| e != name)
                .map(|&e| (name, e))
        })
        .collect()
}

// ── Hashing ─────────────────────────────────────────────────────────────

/// Format an XXH128 digest as a 32-character lowercase hex string.
pub fn format_hash(digest: u128) -> String {
    format!("{:032x}", digest)
}

/// A string that [`parse_hash`] or [`parse_hash_bytes`] rejected because it is
/// not exactly 32 lowercase hexadecimal digits.
///
/// It carries no detail of its own; each caller maps it into its own error type
/// and names the field it was reading.
#[derive(thiserror::Error, Debug, Clone, Copy, PartialEq, Eq)]
#[error("not a 32-character lowercase hexadecimal XXH128 digest")]
pub struct HashParseError;

/// Parse a digest written by [`format_hash`] back into its integer.
///
/// Accepts exactly 32 characters from `0-9a-f`, the form every writer produces
/// and every verifier compares against. Uppercase digits, a sign, and any other
/// length are rejected.
pub fn parse_hash(hex: &str) -> Result<u128, HashParseError> {
    if hex.len() != 32 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(HashParseError);
    }
    u128::from_str_radix(hex, 16).map_err(|_| HashParseError)
}

/// Parse a digest written by [`format_hash`] into the 16 bytes a digest column
/// stores.
///
/// Byte `i` is the hex pair at `[2i, 2i + 2)`, which is the integer's
/// big-endian byte order and the byte string Python's `bytes.fromhex` returns.
/// Accepts the same strings as [`parse_hash`].
pub fn parse_hash_bytes(hex: &str) -> Result<[u8; 16], HashParseError> {
    parse_hash(hex).map(u128::to_be_bytes)
}

#[cfg(test)]
mod tests;
