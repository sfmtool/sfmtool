// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use rayon::prelude::*;
use sfmtool_archive_io::{check_read_version, format_hash, parse_hash, with_archive, with_file};
use sfmtool_progress::Progress;
use xxhash_rust::xxh3::{xxh3_128, Xxh3};
use zip::ZipArchive;

use crate::cache::{Cache, CacheKey, Cached};
use crate::types::*;

#[cfg(windows)]
static NEXT_READER_SLOT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    #[cfg(windows)]
    static READER_SLOT: usize = NEXT_READER_SLOT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // Independent frames can reuse zstd's context. One context per executing
    // thread avoids both per-miss allocation and a decoder mutex shared by workers.
    static FRAME_DECODER: std::cell::RefCell<Option<zstd::bulk::Decompressor<'static>>> = const { std::cell::RefCell::new(None) };
}

/// The count of blocks a whole-file pass has read, reported to a `Progress`
/// as `block` from whichever thread read the block.
///
/// Each count is taken and reported under one lock, so that a smaller count
/// cannot reach the sink after a larger one.
struct BlockCount<'p, 'a> {
    progress: &'p Progress<'a>,
    total: u64,
    done: Mutex<u64>,
}

impl<'p, 'a> BlockCount<'p, 'a> {
    /// Start the count at zero of `total`.
    fn new(progress: &'p Progress<'a>, total: u64) -> Self {
        progress.count(0, Some(total), "block");
        Self {
            progress,
            total,
            done: Mutex::new(0),
        }
    }

    fn check_cancel(&self) -> Result<(), KdfError> {
        Ok(self.progress.check_cancel()?)
    }

    /// Count one more block read.
    fn one_more(&self) {
        let mut done = self
            .done
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *done += 1;
        self.progress.count(*done, Some(self.total), "block");
    }
}

fn decode_frame(frame: &[u8], limit: usize) -> Result<Vec<u8>, std::io::Error> {
    FRAME_DECODER.with(|decoder| {
        let mut decoder = decoder.borrow_mut();
        if decoder.is_none() {
            *decoder = Some(zstd::bulk::Decompressor::new()?);
        }
        decoder
            .as_mut()
            .expect("initialized")
            .decompress(frame, limit)
    })
}

/// The error for a zstd frame that does not decode, named by `what`: a
/// single-frame `.zst` entry, or one block of a `.frames` corpus entry.
///
/// Both are a [`KdfError::Io`] error of kind `InvalidData`, so a verifier
/// treats every undecodable frame alike: as a file it cannot read, as the
/// other formats' verifiers treat an entry that does not decode, rather than
/// as one whose decoded bytes break a rule of the format. Memory running out
/// says nothing about the frame, and keeps its kind, `OutOfMemory`.
pub(crate) fn frame_decode_error(what: &str, e: std::io::Error) -> KdfError {
    let kind = match e.kind() {
        std::io::ErrorKind::OutOfMemory => std::io::ErrorKind::OutOfMemory,
        _ => std::io::ErrorKind::InvalidData,
    };
    KdfError::Io(std::io::Error::new(
        kind,
        format!("zstd decode failed for {what}: {e}"),
    ))
}

/// Decode one zstd frame, named by `what`, or return `None` when it decodes to
/// more than `limit` bytes.
///
/// The one-call decoder reports a buffer that is too small with the same kind
/// of error as a damaged frame. A frame it refuses is therefore decoded once
/// more as a stream, keeping nothing and stopping one byte past `limit`, to
/// tell the two apart. The stream decoder refuses a frame that needs a window
/// over 128 MiB, so one of those that is too long keeps the one-call decoder's
/// error.
///
/// The one-call decoder also reserves all of `limit` for a frame it cannot
/// size, such as a truncated one, before it reads the data. When it runs out of
/// memory and the stream fails too, the error is therefore the stream's, which
/// says whether the frame is damaged. An intact frame that needs a window over
/// 128 MiB is then reported as damaged too; no level [`crate::write_kdf`] takes
/// makes one.
fn decode_at_most(what: &str, frame: &[u8], limit: usize) -> Result<Option<Vec<u8>>, KdfError> {
    match decode_frame(frame, limit) {
        Ok(raw) => Ok(Some(raw).filter(|raw| raw.len() <= limit)),
        Err(e) => {
            let decoded = zstd::Decoder::with_buffer(frame).and_then(|stream| {
                std::io::copy(
                    &mut stream.take((limit as u64).saturating_add(1)),
                    &mut std::io::sink(),
                )
            });
            match decoded {
                Ok(n) if n > limit as u64 => Ok(None),
                Err(streamed) if e.kind() == std::io::ErrorKind::OutOfMemory => {
                    Err(frame_decode_error(what, streamed))
                }
                _ => Err(frame_decode_error(what, e)),
            }
        }
    }
}

/// Decode one zstd frame, named by `what`, that must decode to `expected`
/// bytes. Another length is a [`KdfError::ShapeMismatch`].
fn decode_exactly(what: &str, frame: &[u8], expected: usize) -> Result<Vec<u8>, KdfError> {
    match decode_at_most(what, frame, expected)? {
        Some(raw) if raw.len() == expected => Ok(raw),
        Some(raw) => Err(KdfError::ShapeMismatch(format!(
            "{what} decodes to {} bytes, expected {expected}",
            raw.len()
        ))),
        None => Err(KdfError::ShapeMismatch(format!(
            "{what} decodes to more than the expected {expected} bytes"
        ))),
    }
}

/// Decode the stored bytes of the JSON entry `name`, whose decoded length
/// nothing declares. One longer than `limit` is a [`KdfError::ResourceLimit`].
pub(crate) fn decode_json_entry(
    name: &str,
    stored: &[u8],
    limit: usize,
) -> Result<Vec<u8>, KdfError> {
    sfmtool_archive_io::check_one_zst_frame(name, stored)?;
    decode_at_most(name, stored, limit)?.ok_or_else(|| {
        KdfError::ResourceLimit(format!(
            "{name} decodes to more than its limit of {limit} bytes"
        ))
    })
}

/// Reopen the same Windows file object with independent synchronous I/O state.
/// `try_clone` duplicates the handle but shares that state; reopening by path
/// could attach to a replacement file after an atomic rename.
#[cfg(windows)]
fn independent_read_handle(file: &std::fs::File) -> std::io::Result<std::fs::File> {
    use std::os::windows::io::{AsRawHandle, FromRawHandle};
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::Storage::FileSystem::{
        ReOpenFile, FILE_GENERIC_READ, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
    };
    // SAFETY: file owns a live synchronous file handle throughout this call.
    let handle = unsafe {
        ReOpenFile(
            file.as_raw_handle(),
            FILE_GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            0,
        )
    };
    if handle == INVALID_HANDLE_VALUE {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: ReOpenFile returned a new valid owned handle, transferred exactly once.
    Ok(unsafe { std::fs::File::from_raw_handle(handle) })
}

/// Read an exact byte range without sharing a seek/read critical section.
/// Windows updates the handle cursor, but every call supplies its own offset;
/// no operation on this handle relies on the cursor's previous position.
fn read_at_exact(file: &std::fs::File, mut out: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    while !out.is_empty() {
        #[cfg(windows)]
        let read = std::os::windows::fs::FileExt::seek_read(file, out, offset);
        #[cfg(unix)]
        let read = std::os::unix::fs::FileExt::read_at(file, out, offset);
        #[cfg(not(any(windows, unix)))]
        let read: std::io::Result<usize> = Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "positional file reads unavailable",
        ));
        match read {
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                offset += n as u64;
                out = &mut out[n..];
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Where one framed corpus lives, and how to address a block in it.
///
/// The corpus is one ZIP entry holding one independent zstd frame per block, so
/// reading a block is a seek to a recorded offset rather than a directory
/// lookup. That needs a file handle that can seek freely, separate from the one
/// the `ZipArchive` owns, and the frame boundaries, which are read at open.
struct Corpus {
    #[cfg(any(not(windows), test))]
    file: std::fs::File,
    #[cfg(windows)]
    readers: Vec<std::fs::File>,
    /// Absolute offset of the container entry's stored bytes in the file.
    data_start: u64,
    /// `blocks + 1` frame boundaries; `offsets[b]..offsets[b + 1]` is block `b`.
    offsets: Vec<u64>,
}

impl Corpus {
    fn reader(&self) -> &std::fs::File {
        #[cfg(windows)]
        {
            READER_SLOT.with(|slot| &self.readers[*slot % self.readers.len()])
        }
        #[cfg(not(windows))]
        {
            &self.file
        }
    }
}

fn locate_corpus(
    file: &std::fs::File,
    archive: &mut ZipArchive<std::fs::File>,
    entries: &HashMap<String, u64>,
    container: &str,
    offsets_name: &str,
    blocks: usize,
    options: &KdfOpenOptions,
) -> Result<Corpus, KdfError> {
    let label = if container.starts_with("features/geometry.") {
        "geometry"
    } else {
        "descriptor"
    };
    let raw = read_exact_raw(
        archive,
        entries,
        offsets_name,
        (blocks + 1) * 8,
        options.max_compressed_bytes,
    )?;
    let offsets: Vec<u64> = bytes_to_pod(&raw);
    let entry = archive.by_name(container)?;
    let stored = entry.compressed_size();
    // `zip` gives no offset only for an entry it has not located, and
    // `by_name` locates it.
    let data_start = entry
        .data_start()
        .ok_or_else(|| KdfError::InvalidFormat(format!("{container} has no data offset")))?;
    drop(entry);
    if offsets[0] != 0 {
        return Err(KdfError::InvalidFormat(format!(
            "{label} block offsets do not start at zero"
        )));
    }
    if offsets.windows(2).any(|w| w[1] < w[0]) {
        return Err(KdfError::InvalidFormat(format!(
            "{label} block offsets are not monotonic"
        )));
    }
    if *offsets.last().expect("non-empty") != stored {
        return Err(KdfError::InvalidFormat(format!(
            "{label} block offsets end at {} but {container} stores {stored} bytes",
            offsets.last().expect("non-empty")
        )));
    }
    #[cfg(windows)]
    let readers = (0..options.archive_readers)
        .map(|_| independent_read_handle(file))
        .collect::<std::io::Result<Vec<_>>>()?;
    Ok(Corpus {
        #[cfg(any(not(windows), test))]
        file: file.try_clone()?,
        #[cfg(windows)]
        readers,
        data_start,
        offsets,
    })
}

/// The workspace a `.kdf` file records for its source `.sift` files, or
/// `None` for a corpus with no sources.
///
/// It reads the ZIP directory and `metadata.json.zst` alone, within
/// [`KdfOpenOptions::default`]'s `max_metadata_bytes`, and checks the format
/// and version as [`KdfFile::open`] does, so it needs no scalar type and
/// decodes no tree, descriptor or row map. It is for a caller that only needs
/// to know which features folder an index was built from, as the workspace
/// upgrade does to find the indexes it deletes.
///
/// ```no_run
/// let workspace = sfmtool_kdf_format::read_kdf_workspace("kerry-sift-index.kdf".as_ref())?;
/// if let Some(workspace) = workspace {
///     println!("{}", workspace.contents.feature_prefix_dir);
/// }
/// # Ok::<(), sfmtool_kdf_format::KdfError>(())
/// ```
///
/// # Errors
///
/// [`KdfError`] when the file cannot be opened, is not a ZIP archive, has no
/// `metadata.json.zst` or one larger than the limit, or is not a `.kdf` of
/// the version this build reads.
pub fn read_kdf_workspace(path: &Path) -> Result<Option<KdfWorkspaceMetadata>, KdfError> {
    Ok(read_metadata_only(path)?.workspace)
}

/// The format version of the `.kdf` file at `path`, after checking the file
/// as [`KdfFile::open`] checks it, whatever its scalar type.
///
/// It reads what an open reads: the ZIP directory, `metadata.json.zst`, the
/// integrity directory, the image table and the storage row map,
/// and no tree chunk or block. A version 3 file reads as one, which
/// [`upgrade_kdf`](crate::upgrade_kdf) rewrites as the current version.
///
/// ```no_run
/// let version = sfmtool_kdf_format::read_kdf_version("kerry-sift-index.kdf".as_ref())?;
/// if version < sfmtool_kdf_format::KDF_FORMAT_VERSION {
///     println!("an older index; `sfm ws upgrade` rewrites it");
/// }
/// # Ok::<(), sfmtool_kdf_format::KdfError>(())
/// ```
///
/// # Errors
///
/// [`KdfError`] for any file [`KdfFile::open`] refuses with
/// [`KdfOpenOptions::default`], and for a scalar type the format does not
/// define.
pub fn read_kdf_version(path: &Path) -> Result<u32, KdfError> {
    let metadata = read_metadata_only(path)?;
    match stored_scalar_type(&metadata).map_err(|e| e.in_file(path))? {
        StoredScalar::U8 => drop(KdfFile::<u8>::open(path, KdfOpenOptions::default())?),
        StoredScalar::F32 => drop(KdfFile::<f32>::open(path, KdfOpenOptions::default())?),
    }
    Ok(metadata.version)
}

/// The scalar type a `.kdf`'s metadata names, for a caller that has to pick
/// the `KdfFile` type parameter before it opens the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StoredScalar {
    U8,
    F32,
}

/// The parsed `metadata.json.zst` of the `.kdf` at `path`, read under the
/// default metadata limit, without opening the rest of the file.
pub(crate) fn read_metadata_only(path: &Path) -> Result<Metadata, KdfError> {
    with_archive(path, |archive| {
        let mut entries = HashMap::new();
        for i in 0..archive.len() {
            let entry = archive.by_index(i)?;
            entries.insert(entry.name()?.into_owned(), entry.compressed_size());
        }
        let limit = KdfOpenOptions::default().max_metadata_bytes;
        let raw = read_bounded_json_raw(archive, &entries, "metadata.json.zst", limit)?;
        parse_metadata(&raw)
    })
}

/// The scalar type `metadata` names, or `InvalidFormat` for one the format
/// does not define.
pub(crate) fn stored_scalar_type(metadata: &Metadata) -> Result<StoredScalar, KdfError> {
    match metadata.scalar_type.as_str() {
        "uint8" => Ok(StoredScalar::U8),
        "float32" => Ok(StoredScalar::F32),
        other => Err(KdfError::InvalidFormat(format!(
            "unsupported scalar type {other:?}"
        ))),
    }
}

/// An open immutable `.kdf` snapshot with lazy, integrity-checked payload access.
///
/// An error of a read names the file, as [`KdfFile::open`]'s do.
pub struct KdfFile<S: KdfScalar> {
    path: PathBuf,
    archive: Mutex<ZipArchive<std::fs::File>>,
    entries: HashMap<String, u64>,
    metadata: Metadata,
    hashes: ContentHash,
    storage_rows: Vec<u32>,
    image_table: Option<KdfImageTable>,
    cache: Arc<Cache<S>>,
    max_compressed_bytes: usize,
    max_leaf_features: usize,
    image_count: Option<usize>,
    /// What [`Self::image_feature_span`] answers from: a range for each row of
    /// the image table, made by the first call that needs it.
    image_spans: OnceLock<Vec<Range<u32>>>,
    /// Held by the thread that makes `image_spans`.
    making_image_spans: Mutex<()>,
    corpus: Corpus,
    geometry_corpus: Option<Corpus>,
}

impl<S: KdfScalar> KdfFile<S> {
    /// Open a local seekable archive without decoding tree or descriptor chunks.
    ///
    /// The image table of a file with SIFT sources is read here, so a file
    /// whose image names break the image name rule or repeat is refused at
    /// open, with [`KdfError::InvalidFormat`] in the [`KdfError::InFile`] that
    /// names the file, and no query checks them again.
    ///
    /// The options are checked before the file is touched: an `archive_readers`
    /// that is 0 or above [`KdfOpenOptions::MAX_ARCHIVE_READERS`] is
    /// [`KdfError::InvalidOptions`], and a byte limit of 0 is
    /// [`KdfError::ResourceLimit`].
    pub fn open(path: &Path, options: KdfOpenOptions) -> Result<Self, KdfError> {
        options.check_archive_readers()?;
        if options.cache_bytes == 0
            || options.max_in_flight_bytes == 0
            || options.max_compressed_bytes == 0
            || options.max_metadata_bytes == 0
            || options.max_chunk_bytes == 0
        {
            return Err(KdfError::ResourceLimit(
                "all byte limits must be positive".into(),
            ));
        }
        with_file(path, |file| Self::open_checked(file, path, options))
    }

    /// [`Self::open`] over the open `file` at `path`, with `options` checked.
    fn open_checked(
        file: std::fs::File,
        path: &Path,
        options: KdfOpenOptions,
    ) -> Result<Self, KdfError> {
        let mut archive = ZipArchive::new(file.try_clone()?)?;
        // `zip` indexes central-directory records by name and silently keeps
        // only one record when a malformed archive repeats a filename. Its
        // `len()` and `by_index()` therefore cannot expose duplicates to the
        // loop below. Count the raw records before trusting that unique index.
        // This also keeps duplicate rejection independent of which occurrence
        // the dependency happens to retain.
        let directory_records =
            central_directory_entry_count(file.try_clone()?, archive.central_directory_start())?;
        if directory_records != archive.len() {
            return Err(KdfError::InvalidFormat(
                "duplicate ZIP entry in central directory".into(),
            ));
        }
        let mut entries = HashMap::new();
        let mut directory_bytes = 0usize;
        for i in 0..archive.len() {
            let entry = archive.by_index(i)?;
            let name = entry.name()?.into_owned();
            if entry.is_dir() {
                return Err(KdfError::InvalidFormat(format!(
                    "directory ZIP entry is forbidden: {name}"
                )));
            }
            directory_bytes += name.len() + 64;
            if directory_bytes > options.max_metadata_bytes {
                return Err(KdfError::ResourceLimit(
                    "ZIP directory exceeds max_metadata_bytes".into(),
                ));
            }
            if entry.compression() != zip::CompressionMethod::Stored {
                return Err(KdfError::InvalidFormat(format!(
                    "ZIP entry is not STORE: {name}"
                )));
            }
            if entries
                .insert(name.clone(), entry.compressed_size())
                .is_some()
            {
                return Err(KdfError::InvalidFormat(format!(
                    "duplicate ZIP entry: {name}"
                )));
            }
        }
        // Each subtraction from the budget is of something already refused for
        // being larger than what is left of it.
        let remaining = options.max_metadata_bytes - directory_bytes;
        let metadata_raw = read_bounded_json_raw(
            &mut archive,
            &entries,
            "metadata.json.zst",
            remaining.min(options.max_compressed_bytes),
        )?;
        // The version is checked here, before the integrity directory, not
        // with the rest of the metadata validation after it: a directory
        // written to another version of the format does not parse as this
        // one's, and a person whose index is a version behind should read that
        // rather than a deserializer's account of where the JSON stopped
        // matching.
        let metadata = parse_metadata(&metadata_raw)?;
        let remaining = remaining - metadata_raw.len();
        // Bounded by the metadata budget alone, not by `max_compressed_bytes`.
        // The hash directory is metadata read once at open, while
        // `max_compressed_bytes` exists to cap a per-query decode buffer; tying
        // the two meant a caller who wanted a small query buffer could not open
        // the file at all. It matters because this entry grows with the block
        // count — one digest per descriptor block — so a small block size makes
        // it large: 9.7M descriptors in 4 KiB blocks is ~303,000 digests.
        let hash_raw =
            read_bounded_json_raw(&mut archive, &entries, "content_hash.json.zst", remaining)?;
        let hashes: ContentHash = serde_json::from_slice(&hash_raw)?;
        let largest_item = validate_metadata::<S>(&metadata, &hashes, &options)?;
        if format_hash(xxh3_128(&metadata_raw)) != hashes.metadata_xxh128 {
            return Err(KdfError::Integrity("metadata hash mismatch".into()));
        }
        let images_metadata_raw = if metadata.feature_source == "sift_files" {
            let remaining = remaining - hash_raw.len();
            Some(read_bounded_json_raw(
                &mut archive,
                &entries,
                "images/metadata.json.zst",
                remaining.min(options.max_compressed_bytes),
            )?)
        } else {
            None
        };
        let image_count = images_metadata_raw
            .as_deref()
            .map(serde_json::from_slice::<ImagesMetadata>)
            .transpose()?
            .map(|images| images.image_count as usize);
        check_entry_set::<S>(&metadata, image_count, &entries)?;
        let image_table = match (&images_metadata_raw, image_count) {
            (Some(metadata_raw), Some(count)) => Some(read_image_table(
                &mut archive,
                &entries,
                metadata_raw,
                count,
                hashes.images_xxh128.as_deref().expect("validated"),
                &options,
            )?),
            _ => None,
        };

        let bytes = (metadata.feature_count as usize)
            .checked_mul(4)
            .ok_or_else(|| KdfError::ResourceLimit("address map size overflow".into()))?;
        let validation_scratch = metadata.feature_count as usize;
        if bytes
            .checked_add(validation_scratch)
            .is_none_or(|v| v > options.max_address_map_bytes)
        {
            return Err(KdfError::ResourceLimit(format!(
                "storage row map and validation scratch require more than {} bytes",
                options.max_address_map_bytes
            )));
        }
        let name = format!(
            "features/storage_rows.{}.uint32.zst",
            metadata.feature_count
        );
        let raw = read_exact_raw(
            &mut archive,
            &entries,
            &name,
            bytes,
            options.max_compressed_bytes,
        )?;
        if format_hash(xxh3_128(&raw)) != hashes.storage_rows_xxh128 {
            return Err(KdfError::Integrity("storage-row hash mismatch".into()));
        }
        let storage_rows: Vec<u32> = bytes_to_pod(&raw);
        validate_permutation(
            &storage_rows,
            metadata.feature_count as usize,
            "storage row map",
        )?;

        // Descriptor and geometry frame tables are metadata: opening locates
        // them, but no frame is read until its block is requested.
        let blocks =
            (metadata.feature_count as usize).div_ceil(metadata.descriptor_block_rows as usize);
        let descriptor_container =
            corpus_entry_name::<S>(metadata.feature_count as usize, metadata.dimension as usize);
        let descriptor_offsets = block_offsets_entry_name(blocks + 1);
        let corpus = locate_corpus(
            &file,
            &mut archive,
            &entries,
            &descriptor_container,
            &descriptor_offsets,
            blocks,
            &options,
        )?;
        let geometry_corpus = if metadata.feature_source == "sift_files" {
            let geometry_container = geometry_entry_name(metadata.feature_count as usize);
            let geometry_offsets = geometry_block_offsets_entry_name(blocks + 1);
            Some(locate_corpus(
                &file,
                &mut archive,
                &entries,
                &geometry_container,
                &geometry_offsets,
                blocks,
                &options,
            )?)
        } else {
            None
        };
        let address_map_bytes = std::mem::size_of_val(storage_rows.as_slice());
        // The largest item a caller may ask for bounds the shard count: admission
        // is per shard, so a shard too small for one chunk could never admit it.
        let cache = Cache::new(
            options.cache_bytes,
            options.max_in_flight_bytes,
            address_map_bytes,
            largest_item,
        );
        Ok(Self {
            path: path.to_path_buf(),
            archive: Mutex::new(archive),
            entries,
            metadata,
            hashes,
            storage_rows,
            image_table,
            cache,
            max_compressed_bytes: options.max_compressed_bytes,
            max_leaf_features: options.max_leaf_features,
            image_count,
            image_spans: OnceLock::new(),
            making_image_spans: Mutex::new(()),
            corpus,
            geometry_corpus,
        })
    }

    /// Number of corpus features and valid feature IDs.
    pub fn len(&self) -> usize {
        self.metadata.feature_count as usize
    }
    /// Whether the corpus contains no features.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Number of scalar coordinates in each descriptor.
    pub fn dim(&self) -> usize {
        self.metadata.dimension as usize
    }
    /// Number of images whose features the corpus holds, read at open and
    /// free to ask; every origin's `image_index` is below it. `None` for a
    /// generic file, which records no source images.
    pub fn image_count(&self) -> Option<usize> {
        self.image_count
    }
    /// Number of trees in the forest.
    pub fn tree_count(&self) -> usize {
        self.metadata.trees.len()
    }
    /// Wire-format scalar name (`"uint8"` or `"float32"`).
    pub fn scalar_type(&self) -> &str {
        &self.metadata.scalar_type
    }
    /// Whether the file embeds SIFT centers and affine shapes.
    pub fn has_feature_geometry(&self) -> bool {
        self.geometry_corpus.is_some()
    }
    /// Configured maximum feature count accepted by [`Self::leaf`].
    pub fn options_max_leaf_features(&self) -> usize {
        self.max_leaf_features
    }
    /// Root address for a tree, or `None` for an empty tree or invalid tree index.
    pub fn root(&self, tree: usize) -> Option<NodeAddress> {
        self.metadata.trees.get(tree)?.root.map(|v| NodeAddress {
            chunk: v[0],
            local: v[1],
            logical: 0,
        })
    }
    /// Feature IDs in stored corpus order: entry `r` is the feature at row `r`.
    ///
    /// The inverse of the stored row map, and the order a self-join should visit
    /// its queries in — consecutive rows share a descriptor block, so reading
    /// them in this order is what lets a bounded cache serve a corpus it cannot
    /// hold.
    pub fn storage_order(&self) -> Vec<u32> {
        let rows = &self.storage_rows;
        let mut order = vec![0u32; rows.len()];
        for (id, &row) in rows.iter().enumerate() {
            order[row as usize] = id as u32;
        }
        order
    }

    /// The whole-file content hash the writer recorded, as 32 lowercase hex
    /// characters.
    ///
    /// Read from `content_hash.json.zst` at open and not recomputed, so it is
    /// free to ask. It covers every section of the file, so two files with the
    /// same hash hold the same corpus, trees and image table, which is what
    /// lets a file derived from an index record which index that was.
    pub fn content_xxh128(&self) -> &str {
        &self.hashes.content_xxh128
    }

    /// The writer's recorded build settings, if it left any.
    ///
    /// Provenance is free-form, so this returns the raw value rather than a typed
    /// record: the format does not constrain what a writer puts there, and a
    /// reader that rebuilds an index wants the settings without the format having
    /// to agree with the builder about their shape.
    pub fn provenance(&self) -> Option<&serde_json::Value> {
        self.metadata.provenance.as_ref()
    }

    /// Descriptor rows per block, and how many blocks there are.
    ///
    /// Together with [`storage_order`](Self::storage_order) these let a caller
    /// read the corpus a block at a time instead of a descriptor at a time.
    pub fn descriptor_block_shape(&self) -> (usize, usize) {
        let rows = self.metadata.descriptor_block_rows as usize;
        (rows, self.len().div_ceil(rows))
    }

    /// Every vector in one descriptor block, row-major.
    ///
    /// Bulk counterpart to [`vector`](Self::vector). Reading a
    /// corpus through the single-vector accessor costs a cache lookup, an `Arc`
    /// clone and a lock acquisition *per descriptor*, which on a nine-million
    /// descriptor corpus is slower than rebuilding the index from scratch. This
    /// pays those once per block.
    pub fn descriptor_block_vectors(&self, block: u32) -> Result<Vec<S>, KdfError> {
        let pin = self.descriptor_block(block)?;
        let Cached::Descriptor(vectors) = &*pin else {
            unreachable!("descriptor key yields descriptors")
        };
        Ok(vectors.clone())
    }

    /// Every SIFT geometry row corresponding to one descriptor block.
    ///
    /// Row `r` is `[[x, y], [a11, a12], [a21, a22]]`. Descriptor and geometry
    /// blocks share storage order and row boundaries, so the vectors returned by
    /// [`descriptor_block_vectors`](Self::descriptor_block_vectors) correlate
    /// positionally with these rows. Generic-vector files return `None`.
    pub fn feature_geometry_block(
        &self,
        block: u32,
    ) -> Result<Option<Vec<FeatureGeometry>>, KdfError> {
        let Some(corpus) = &self.geometry_corpus else {
            return Ok(None);
        };
        let pin = self.geometry_block(corpus, block)?;
        let Cached::Geometry(rows) = &*pin else {
            unreachable!("geometry key yields geometry")
        };
        Ok(Some(rows.clone()))
    }

    /// Chunks in one tree, or `None` for an invalid tree index. An empty tree
    /// has zero.
    pub fn chunk_count(&self, tree: usize) -> Option<usize> {
        Some(self.metadata.trees.get(tree)?.chunks.len())
    }

    /// A whole decoded chunk, copied out of the cache.
    ///
    /// The node-at-a-time accessors are what a query wants; rebuilding an
    /// in-memory forest wants the opposite, every node of every chunk exactly
    /// once, and going through them would decode each chunk once per node it
    /// holds. The copy is deliberate: the caller keeps the result while the pin
    /// is released, so a bulk read does not hold the cache full of chunks it has
    /// already finished with.
    pub fn decoded_chunk(&self, tree: u32, chunk: u32) -> Result<DecodedTreeChunk<S>, KdfError> {
        let pin = self.tree_chunk(tree, chunk)?;
        let Cached::Tree(decoded) = &*pin else {
            unreachable!("tree key yields a tree chunk")
        };
        Ok(decoded.clone())
    }

    /// Snapshot the handle's cache and lazy-read counters and gauges.
    pub fn io_stats(&self) -> KdfIoStats {
        self.cache.stats()
    }
    /// Zero the cumulative I/O counters, keeping resident and in-flight bytes.
    ///
    /// The peaks restart from the current gauges rather than from zero. A
    /// benchmark uses this to separate an open from the queries that follow it,
    /// or a cold pass from a warm one, without reopening the file.
    pub fn reset_io_stats(&self) {
        self.cache.reset_counters();
    }

    /// Borrow one decoded tree chunk for an operation. The callback must not
    /// request another cache entry: admission can wait for this pin to drop.
    /// Its error is one of reading the file, and is returned naming it.
    pub fn with_tree_chunk<R>(
        &self,
        tree: u32,
        chunk: u32,
        visit: impl FnOnce(&DecodedTreeChunk<S>) -> Result<R, KdfError>,
    ) -> Result<R, KdfError> {
        let pin = self.tree_chunk(tree, chunk)?;
        let Cached::Tree(chunk) = &*pin else {
            unreachable!()
        };
        visit(chunk).map_err(|e| e.in_file(&self.path))
    }

    /// Visit vectors in the supplied order, borrowing consecutive rows
    /// from the same block under one pin. The callback must not access the cache.
    /// Order is preserved because equal-distance search results use encounter order.
    pub fn with_vectors(
        &self,
        ids: &[u32],
        mut visit: impl FnMut(u32, &[S]),
    ) -> Result<(), KdfError> {
        let rows = &self.storage_rows;
        let q = self.metadata.descriptor_block_rows as usize;
        let row_of = |id: u32| {
            rows.get(id as usize)
                .copied()
                .map(|r| r as usize)
                .ok_or_else(|| KdfError::InvalidQuery("feature ID out of range".into()))
        };
        let mut at = 0;
        while at < ids.len() {
            let block = row_of(ids[at])? / q;
            let pin = self.descriptor_block(block as u32)?;
            let Cached::Descriptor(vectors) = &*pin else {
                unreachable!()
            };
            while at < ids.len() {
                let row = row_of(ids[at])?;
                if row / q != block {
                    break;
                }
                let base = (row % q) * self.dim();
                visit(ids[at], &vectors[base..base + self.dim()]);
                at += 1;
            }
        }
        Ok(())
    }

    /// Read a single node, retaining no cache pin on return.
    pub fn node(&self, tree: u32, address: NodeAddress) -> Result<DecodedNode<S>, KdfError> {
        let pin = self.tree_chunk(tree, address.chunk)?;
        let Cached::Tree(chunk) = &*pin else {
            unreachable!()
        };
        let node = *chunk
            .nodes
            .get(address.local as usize)
            .ok_or_else(|| KdfError::InvalidQuery("node local index out of range".into()))?;
        // The parent-stored logical ID must agree with the addressed child.
        // Every node of the chunk has one.
        if chunk.logical_node_ids[address.local as usize] != address.logical {
            return Err(KdfError::InvalidFormat(
                "child logical ID does not match addressed node".into(),
            )
            .in_file(&self.path));
        }
        Ok(node)
    }

    /// Copy a leaf's ordered members, releasing its chunk pin.
    pub fn leaf(&self, tree: u32, address: NodeAddress) -> Result<DecodedLeaf, KdfError> {
        let pin = self.tree_chunk(tree, address.chunk)?;
        let Cached::Tree(chunk) = &*pin else {
            unreachable!()
        };
        let node = chunk
            .nodes
            .get(address.local as usize)
            .ok_or_else(|| KdfError::InvalidQuery("leaf local index out of range".into()))?;
        let DecodedNode::Leaf { start, len } = *node else {
            return Err(KdfError::InvalidQuery("address is not a leaf".into()));
        };
        if len as usize > self.max_leaf_features {
            return Err(KdfError::ResourceLimit(format!(
                "leaf has {len} features; max_leaf_features={}",
                self.max_leaf_features
            ))
            .in_file(&self.path));
        }
        let range = start as usize..(start + len) as usize;
        Ok(DecodedLeaf {
            feature_ids: chunk.feature_ids[range].to_vec(),
        })
    }

    /// Total nodes in one tree, summed over its chunks, or `None` for an
    /// invalid tree index. An empty tree has zero.
    ///
    /// A caller sizing a per-query visited-node set needs this without decoding
    /// anything; the chunk directory already holds it.
    pub fn tree_node_count(&self, tree: usize) -> Option<usize> {
        let chunks = &self.metadata.trees.get(tree)?.chunks;
        Some(chunks.iter().map(|c| c.node_count as usize).sum())
    }

    /// [`vector`](Self::vector) into a caller-owned buffer.
    ///
    /// The allocating form returns a fresh `Vec` per descriptor, which a search
    /// calls once per checked candidate — so a batch of queries spends much of
    /// its time in the allocator rather than in distance work. This reuses one
    /// buffer across a whole query.
    pub fn vector_into(&self, feature_id: u32, out: &mut Vec<S>) -> Result<(), KdfError> {
        let rows = &self.storage_rows;
        let row = *rows
            .get(feature_id as usize)
            .ok_or_else(|| KdfError::InvalidQuery("feature ID out of range".into()))?
            as usize;
        let q = self.metadata.descriptor_block_rows as usize;
        let pin = self.descriptor_block((row / q) as u32)?;
        let Cached::Descriptor(vectors) = &*pin else {
            unreachable!()
        };
        let base = (row % q) * self.dim();
        out.clear();
        out.extend_from_slice(&vectors[base..base + self.dim()]);
        Ok(())
    }

    /// Copy one vector from the corpus.
    pub fn vector(&self, feature_id: u32) -> Result<Vec<S>, KdfError> {
        let rows = &self.storage_rows;
        let row = *rows
            .get(feature_id as usize)
            .ok_or_else(|| KdfError::InvalidQuery("feature ID out of range".into()))?
            as usize;
        let q = self.metadata.descriptor_block_rows as usize;
        let block = row / q;
        let within = row % q;
        let pin = self.descriptor_block(block as u32)?;
        let Cached::Descriptor(vectors) = &*pin else {
            unreachable!()
        };
        let base = within * self.dim();
        Ok(vectors[base..base + self.dim()].to_vec())
    }

    /// Copy one feature's image-space center and affine footprint.
    pub fn feature_geometry(&self, feature_id: u32) -> Result<Option<FeatureGeometry>, KdfError> {
        let Some(corpus) = &self.geometry_corpus else {
            return Ok(None);
        };
        let row = *self
            .storage_rows
            .get(feature_id as usize)
            .ok_or_else(|| KdfError::InvalidQuery("feature ID out of range".into()))?
            as usize;
        let q = self.metadata.descriptor_block_rows as usize;
        let pin = self.geometry_block(corpus, (row / q) as u32)?;
        let Cached::Geometry(rows) = &*pin else {
            unreachable!()
        };
        Ok(Some(rows[row % q]))
    }

    /// Resolve feature geometry in request order, including repeated IDs.
    pub fn resolve_feature_geometry(
        &self,
        feature_ids: &[u32],
    ) -> Result<Option<Vec<FeatureGeometry>>, KdfError> {
        if self.geometry_corpus.is_none() {
            return Ok(None);
        }
        feature_ids
            .iter()
            .map(|&id| Ok(self.feature_geometry(id)?.expect("geometry corpus exists")))
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
    }

    /// Resolve mappings in request order, including repeated feature IDs.
    ///
    /// Consecutive IDs of one origin block share a cache pin, so a run of them
    /// takes the cache's lock once.
    pub fn resolve_origins(
        &self,
        feature_ids: &[u32],
    ) -> Result<Option<Vec<FeatureOrigin>>, KdfError> {
        if self.metadata.feature_source == "none" {
            return Ok(None);
        }
        let rows = self.metadata.origin_block_rows.expect("validated") as usize;
        let block_of = |id: u32| {
            if id as usize >= self.len() {
                return Err(KdfError::InvalidQuery(format!(
                    "feature ID {id} is out of range"
                )));
            }
            Ok(id as usize / rows)
        };
        let mut out = Vec::with_capacity(feature_ids.len());
        while let Some(&first) = feature_ids.get(out.len()) {
            let block = block_of(first)?;
            let pin = self.origin_block(block as u32)?;
            let Cached::Origin(origins) = &*pin else {
                unreachable!()
            };
            while let Some(&id) = feature_ids.get(out.len()) {
                if block_of(id)? != block {
                    break;
                }
                out.push(origins[id as usize % rows]);
            }
        }
        Ok(Some(out))
    }

    /// The range of feature IDs from the first to the last feature of the image
    /// at row `image_index` of the image table. It is empty for an image with no
    /// features and for a row past the table's end, and `None` for a corpus with
    /// no source images.
    ///
    /// Every feature of the image is in the range. Where the corpus holds its
    /// images one after another, as the indexes sfmtool builds do, no feature of
    /// another image is. The format allows any order, so a caller checks the
    /// origins of the range.
    ///
    /// The first call reads every origin block, one pin at a time, and keeps the
    /// ranges of all images, 8 bytes an image, for as long as the file is open.
    /// It reports to `progress` the count of corpus `feature`s read and checks it
    /// for a cancel before each block. Calls made meanwhile wait for its ranges;
    /// if it fails or is cancelled, it keeps nothing and one of them reads the
    /// blocks in its turn.
    pub fn image_feature_span(
        &self,
        image_index: u32,
        progress: &Progress<'_>,
    ) -> Result<Option<Range<u32>>, KdfError> {
        let (Some(rows), Some(images)) = (self.metadata.origin_block_rows, self.image_count) else {
            return Ok(None);
        };
        let spans = match self.image_spans.get() {
            Some(spans) => spans,
            None => self.make_image_spans(rows as usize, images, progress)?,
        };
        Ok(Some(
            spans.get(image_index as usize).cloned().unwrap_or(0..0),
        ))
    }

    /// The ranges of all `images`, read from the origin blocks of `rows` rows
    /// unless another thread has made them by the time this one may.
    ///
    /// The caller holds no cache pin: the thread that makes the ranges may wait
    /// for the cache to have room.
    fn make_image_spans(
        &self,
        rows: usize,
        images: usize,
        progress: &Progress<'_>,
    ) -> Result<&[Range<u32>], KdfError> {
        // The lock guards no data, so a panic under it leaves nothing half made.
        let _making = self
            .making_image_spans
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(spans) = self.image_spans.get() {
            return Ok(spans);
        }
        let total = self.len();
        let mut spans = vec![0..0; images];
        for block in 0..total.div_ceil(rows) {
            progress.check_cancel()?;
            let start = block * rows;
            progress.count(start as u64, Some(total as u64), "feature");
            let pin = self.origin_block(block as u32)?;
            let Cached::Origin(origins) = &*pin else {
                unreachable!()
            };
            for (within, origin) in origins.iter().enumerate() {
                let id = (start + within) as u32;
                // Loading the block checked the image's row.
                let span: &mut Range<u32> = &mut spans[origin.image_index as usize];
                if span.start == span.end {
                    span.start = id;
                }
                span.end = id + 1;
            }
        }
        progress.count(total as u64, Some(total as u64), "feature");
        Ok(self.image_spans.get_or_init(|| spans))
    }

    /// The image table, read at open; `None` for a corpus with no source
    /// images.
    pub fn image_table(&self) -> Option<&KdfImageTable> {
        self.image_table.as_ref()
    }

    /// The workspace the corpus's `.sift` files are in, as the file records it
    /// ([`read_kdf_workspace`] reads it without opening the rest); `None` for
    /// a corpus with no source images.
    pub fn workspace(&self) -> Option<&KdfWorkspaceMetadata> {
        self.metadata.workspace.as_ref()
    }

    /// The format version the file was written in, which is
    /// [`KDF_FORMAT_VERSION`] or an older version this build reads.
    pub fn format_version(&self) -> u32 {
        self.metadata.version
    }

    pub(crate) fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// Recompute the digest of every section an open does not read, from the
    /// bytes on disk, and compare it with the recorded one.
    ///
    /// With the open, this is the whole of the file's integrity check. Opening
    /// verifies the digests of the things it reads eagerly — the metadata, the
    /// image table and the corpus row map — and that the recorded section
    /// digests fold to the recorded whole-file one, and nothing else; a tree
    /// chunk, a descriptor block, a geometry block or an origin block decoded
    /// on demand is checked for shape and for the constraints its content must
    /// satisfy, but its bytes are not hashed. The cost of hashing them is
    /// proportional to the whole file, which is a price a query cannot pay and
    /// a deliberate audit can.
    ///
    /// Every block is read, so this is a full pass over the file. The corpus and
    /// geometry sections divide across the thread pool, because a block there is
    /// addressed by offset and needs no shared reader; the tree chunks and the
    /// origin blocks are ZIP entries read through one archive, and stay in order.
    ///
    /// `progress` receives the count of blocks read, as `block`: every origin,
    /// descriptor and geometry block and every tree chunk. A cancel stops the
    /// pass before its next block, with [`KdfError::Cancelled`].
    pub fn verify_content(&self, progress: &Progress<'_>) -> Result<(), KdfError> {
        self.check_digests(progress)
            .map_err(|e| e.in_file(&self.path))
    }

    /// [`Self::verify_content`], whose errors do not name the file.
    fn check_digests(&self, progress: &Progress<'_>) -> Result<(), KdfError> {
        let has_sources = self.metadata.feature_source == "sift_files";
        let corpus_blocks = self
            .len()
            .div_ceil(self.metadata.descriptor_block_rows as usize);
        let origin_blocks = match self.metadata.origin_block_rows {
            Some(rows) if has_sources => self.len().div_ceil(rows as usize),
            _ => 0,
        };
        let geometry_blocks = if self.geometry_corpus.is_some() {
            corpus_blocks
        } else {
            0
        };
        let chunks: usize = self.metadata.trees.iter().map(|t| t.chunks.len()).sum();
        let blocks = BlockCount::new(
            progress,
            (origin_blocks + corpus_blocks + geometry_blocks + chunks) as u64,
        );
        if has_sources {
            check_section(
                "origins",
                self.hashes.origins_xxh128.as_deref().expect("validated"),
                self.origin_block_digests(&blocks)?,
            )?;
        }
        check_section(
            "descriptors",
            &self.hashes.descriptors_xxh128,
            self.corpus_block_digests(&self.corpus, "descriptor", &blocks)?,
        )?;
        if let Some(corpus) = self.geometry_corpus.as_ref() {
            check_section(
                "geometry",
                self.hashes.geometry_xxh128.as_deref().expect("validated"),
                self.corpus_block_digests(corpus, "geometry", &blocks)?,
            )?;
        }
        check_section(
            "trees",
            &self.hashes.trees_xxh128,
            self.tree_chunk_digests(&blocks)?,
        )
    }

    /// Digest every block of one blocked corpus, in block order.
    fn corpus_block_digests(
        &self,
        corpus: &Corpus,
        label: &str,
        blocks_read: &BlockCount<'_, '_>,
    ) -> Result<Vec<u128>, KdfError> {
        let q = self.metadata.descriptor_block_rows as usize;
        let blocks = self.len().div_ceil(q);
        let row_bytes = if label == "geometry" {
            std::mem::size_of::<FeatureGeometry>()
        } else {
            self.dim() * std::mem::size_of::<S>()
        };
        (0..blocks)
            .into_par_iter()
            .map(|b| {
                blocks_read.check_cancel()?;
                let rows = q.min(self.len() - b * q);
                let (raw, _) = self.read_corpus_frame(corpus, label, b as u32, rows * row_bytes)?;
                blocks_read.one_more();
                Ok(xxh3_128(&raw))
            })
            .collect()
    }

    /// Digest every origin block, in block order, as the writer composed them.
    fn origin_block_digests(
        &self,
        blocks_read: &BlockCount<'_, '_>,
    ) -> Result<Vec<u128>, KdfError> {
        let q = self.metadata.origin_block_rows.expect("validated") as usize;
        let blocks = self.len().div_ceil(q);
        let mut out = Vec::with_capacity(blocks);
        for b in 0..blocks {
            blocks_read.check_cancel()?;
            let r = q.min(self.len() - b * q);
            let a_name = format!("origins/{b}/image_indexes.{r}.uint32.zst");
            let f_name = format!("origins/{b}/image_feature_indexes.{r}.uint32.zst");
            let mut archive = self.archive.lock().unwrap();
            let a_raw = read_exact_raw(
                &mut archive,
                &self.entries,
                &a_name,
                r * 4,
                self.max_compressed_bytes,
            )?;
            let f_raw = read_exact_raw(
                &mut archive,
                &self.entries,
                &f_name,
                r * 4,
                self.max_compressed_bytes,
            )?;
            drop(archive);
            let mut h = Xxh3::new();
            h.update(&a_raw);
            h.update(&f_raw);
            out.push(h.digest128());
            blocks_read.one_more();
        }
        Ok(out)
    }

    /// Digest every packed tree chunk, in tree order and then chunk order.
    fn tree_chunk_digests(&self, blocks_read: &BlockCount<'_, '_>) -> Result<Vec<u128>, KdfError> {
        let mut out = Vec::new();
        for (ti, tree) in self.metadata.trees.iter().enumerate() {
            for (ci, meta) in tree.chunks.iter().enumerate() {
                blocks_read.check_cancel()?;
                let m = meta.node_count as usize;
                let p = meta.feature_count as usize;
                let name = chunk_entry_name::<S>(ti, ci, m, p);
                let spans = chunk_spans::<S>(m, p);
                let mut archive = self.archive.lock().unwrap();
                let raw = read_exact_raw(
                    &mut archive,
                    &self.entries,
                    &name,
                    spans.total,
                    self.max_compressed_bytes,
                )?;
                drop(archive);
                out.push(xxh3_128(&raw));
                blocks_read.one_more();
            }
        }
        Ok(out)
    }

    /// The cache's entry for `key`, decoded by `load` when the cache does not
    /// hold it. An error of either names the file.
    fn cached(
        &self,
        key: CacheKey,
        decoded_bytes: usize,
        load: impl FnOnce() -> Result<(Cached<S>, u64), KdfError>,
    ) -> Result<crate::cache::CachePin<'_, S>, KdfError> {
        self.cache
            .get_or_load(key, decoded_bytes, load)
            .map_err(|e| e.in_file(&self.path))
    }

    fn tree_chunk(&self, tree: u32, chunk: u32) -> Result<crate::cache::CachePin<'_, S>, KdfError> {
        let meta = self
            .metadata
            .trees
            .get(tree as usize)
            .and_then(|t| t.chunks.get(chunk as usize))
            .ok_or_else(|| KdfError::InvalidQuery("tree chunk address out of range".into()))?;
        // Opening the file checked that the size fits a `usize`.
        self.cached(
            CacheKey::Tree(tree, chunk),
            meta.decoded_bytes as usize,
            || self.load_tree_chunk(tree, chunk, meta),
        )
    }

    fn load_tree_chunk(
        &self,
        tree: u32,
        chunk: u32,
        meta: &ChunkMetadata,
    ) -> Result<(Cached<S>, u64), KdfError> {
        let m = meta.node_count as usize;
        let p = meta.feature_count as usize;
        let name = chunk_entry_name::<S>(tree as usize, chunk as usize, m, p);
        let spans = chunk_spans::<S>(m, p);
        let mut archive = self.archive.lock().unwrap();
        let (raw, topology_bytes) = read_exact_counted(
            &mut archive,
            &self.entries,
            &name,
            spans.total,
            self.max_compressed_bytes,
        )?;
        drop(archive);
        let columns: Vec<u32> = bytes_to_pod(&raw[..spans.nodes_end]);
        let splits: Vec<S> = bytes_to_pod(&raw[spans.nodes_end..spans.splits_end]);
        let feature_ids: Vec<u32> = bytes_to_pod(&raw[spans.splits_end..spans.total]);
        let nodes = decode_nodes(&self.metadata, tree as usize, &columns, &splits, m, p)?;
        if feature_ids
            .iter()
            .any(|&id| id >= self.metadata.feature_count)
        {
            return Err(KdfError::InvalidFormat("feature ID out of range".into()));
        }
        let logical_node_ids = (0..m).map(|i| columns[m + i]).collect();
        Ok((
            Cached::Tree(DecodedTreeChunk {
                logical_node_ids,
                nodes,
                feature_ids,
                decoded_bytes: meta.decoded_bytes as usize,
            }),
            topology_bytes,
        ))
    }

    /// Decode one frame out of a corpus container. The caller has checked that
    /// `block` is in the corpus, which has one more offset than blocks.
    ///
    /// A seek to a recorded offset, not a directory lookup: the container is a
    /// single ZIP entry whose stored bytes are the blocks' frames back to back.
    /// Returns the decoded bytes and the compressed length actually read, so the
    /// cache's byte accounting is unchanged from when each block was its own
    /// entry.
    fn read_corpus_frame(
        &self,
        corpus: &Corpus,
        label: &str,
        block: u32,
        declared: usize,
    ) -> Result<(Vec<u8>, u64), KdfError> {
        let b = block as usize;
        let (from, to) = (corpus.offsets[b], corpus.offsets[b + 1]);
        let length = (to - from) as usize;
        if length > self.max_compressed_bytes {
            return Err(KdfError::ResourceLimit(format!(
                "{label} block {block} frame is {length} bytes, over the limit"
            )));
        }
        let mut frame = vec![0u8; length];
        read_at_exact(corpus.reader(), &mut frame, corpus.data_start + from)?;
        // The decoder below would expand every frame in the range and skip a
        // skippable one, so the one-frame rule of a `.frames` block is checked
        // first.
        sfmtool_archive_io::check_one_block_frame(&format!("{label} block {block}"), &frame)?;
        // Bound the decode by what the caller declared: a frame that expands
        // beyond its block's row count is malformed, and refusing it here keeps
        // the cache's reservation honest.
        let raw = decode_exactly(&format!("{label} block {block}"), &frame, declared)?;
        Ok((raw, length as u64))
    }

    fn descriptor_block(&self, block: u32) -> Result<crate::cache::CachePin<'_, S>, KdfError> {
        let q = self.metadata.descriptor_block_rows as usize;
        // Compared as a block number: `block * q` can wrap a 32-bit `usize`.
        if block as usize >= self.len().div_ceil(q) {
            return Err(KdfError::InvalidQuery(
                "descriptor block out of range".into(),
            ));
        }
        let start = block as usize * q;
        let r = q.min(self.len() - start);
        let declared = r * self.dim() * std::mem::size_of::<S>();
        self.cached(CacheKey::Descriptor(block), declared, || {
            let (raw, compressed) =
                self.read_corpus_frame(&self.corpus, "descriptor", block, declared)?;
            let values: Vec<S> = bytes_to_pod(&raw);
            if values.iter().any(|&x| !x.is_finite()) {
                return Err(KdfError::InvalidFormat(
                    "descriptor block contains non-finite vector".into(),
                ));
            }
            Ok((Cached::Descriptor(values), compressed))
        })
    }

    fn geometry_block(
        &self,
        corpus: &Corpus,
        block: u32,
    ) -> Result<crate::cache::CachePin<'_, S>, KdfError> {
        let q = self.metadata.descriptor_block_rows as usize;
        // Compared as a block number, as in `descriptor_block`.
        if block as usize >= self.len().div_ceil(q) {
            return Err(KdfError::InvalidQuery("geometry block out of range".into()));
        }
        let start = block as usize * q;
        let rows = q.min(self.len() - start);
        let declared = rows * std::mem::size_of::<FeatureGeometry>();
        self.cached(CacheKey::Geometry(block), declared, || {
            let (raw, compressed) = self.read_corpus_frame(corpus, "geometry", block, declared)?;
            let values: Vec<FeatureGeometry> = bytes_to_pod(&raw);
            if values.iter().flatten().flatten().any(|v| !v.is_finite()) {
                return Err(KdfError::InvalidFormat(
                    "geometry block contains non-finite value".into(),
                ));
            }
            Ok((Cached::Geometry(values), compressed))
        })
    }

    /// The origins of `block`, which the caller has checked is in the file.
    fn origin_block(&self, block: u32) -> Result<crate::cache::CachePin<'_, S>, KdfError> {
        let q = self.metadata.origin_block_rows.expect("validated") as usize;
        let start = block as usize * q;
        let r = q.min(self.len() - start);
        let declared = r * 8;
        self.cached(CacheKey::Origin(block), declared, || {
            let a_name = format!("origins/{block}/image_indexes.{r}.uint32.zst");
            let f_name = format!("origins/{block}/image_feature_indexes.{r}.uint32.zst");
            let mut archive = self.archive.lock().unwrap();
            let (a_raw, a) = read_exact_counted(
                &mut archive,
                &self.entries,
                &a_name,
                r * 4,
                self.max_compressed_bytes,
            )?;
            let (f_raw, f) = read_exact_counted(
                &mut archive,
                &self.entries,
                &f_name,
                r * 4,
                self.max_compressed_bytes,
            )?;
            drop(archive);
            let images: Vec<u32> = bytes_to_pod(&a_raw);
            let features: Vec<u32> = bytes_to_pod(&f_raw);
            let origins: Vec<FeatureOrigin> = images
                .into_iter()
                .zip(features)
                .map(|(image_index, image_feature_index)| FeatureOrigin {
                    image_index,
                    image_feature_index,
                })
                .collect();
            if origins
                .iter()
                .any(|o| o.image_index as usize >= self.image_count.expect("validated"))
            {
                return Err(KdfError::InvalidFormat(
                    "origin image index out of range".into(),
                ));
            }
            Ok((Cached::Origin(origins), a + f))
        })
    }
}

/// Fold one section's per-item digests and compare against what is stored.
fn check_section(what: &str, stored: &str, items: Vec<u128>) -> Result<(), KdfError> {
    let mut section = sfmtool_archive_io::SectionDigests::new();
    for digest in items {
        section.push(digest);
    }
    if format_hash(section.finish()) != stored {
        return Err(KdfError::Integrity(format!("{what} hash mismatch")));
    }
    Ok(())
}

/// Count file records in the raw central directory.
///
/// ZIP's central file header is 46 bytes including its signature, followed by
/// variable name, extra-field and comment bytes. ZIP64 changes values inside
/// the extra field but not this framing, so no multi-gigabyte fixture is needed
/// to keep duplicate-name detection working for either form.
fn central_directory_entry_count(mut file: std::fs::File, start: u64) -> Result<usize, KdfError> {
    const CENTRAL_FILE_HEADER: u32 = 0x0201_4b50;
    file.seek(SeekFrom::Start(start))?;
    let mut count = 0usize;
    loop {
        let mut signature = [0u8; 4];
        file.read_exact(&mut signature)?;
        if u32::from_le_bytes(signature) != CENTRAL_FILE_HEADER {
            break;
        }
        let mut fixed = [0u8; 42];
        file.read_exact(&mut fixed)?;
        let name = u16::from_le_bytes([fixed[24], fixed[25]]) as i64;
        let extra = u16::from_le_bytes([fixed[26], fixed[27]]) as i64;
        let comment = u16::from_le_bytes([fixed[28], fixed[29]]) as i64;
        file.seek(SeekFrom::Current(name + extra + comment))?;
        count += 1;
    }
    Ok(count)
}

/// Parse `metadata.json` after refusing a version this build does not read.
///
/// The version is read from the JSON before any other field is parsed, so a
/// file of another version is refused for its version even when that version
/// gives a required field another type or drops it. A version this build
/// neither writes nor reads is refused in either direction, with a message
/// that names the remedy, because an index is derived from the `.sift` files
/// it was built from and rebuilding it is the whole fix. A `version` that is
/// absent or not an unsigned integer is left to the typed parse, which
/// refuses it.
pub(crate) fn parse_metadata_of_a_read_version(raw: &[u8]) -> Result<Metadata, KdfError> {
    let value: serde_json::Value = serde_json::from_slice(raw)?;
    if let Some(version) = value.get("version").and_then(serde_json::Value::as_u64) {
        check_read_version::<KDF_OLDEST_READ_VERSION, KDF_FORMAT_VERSION>(version).map_err(
            |_| {
                KdfError::InvalidFormat(format!(
                    "this is a version {version} index and this build reads versions \
                     {KDF_OLDEST_READ_VERSION} to {KDF_FORMAT_VERSION}; rebuild the index"
                ))
            },
        )?;
    }
    Ok(serde_json::from_value(value)?)
}

/// Parse `metadata.json`, refuse a file this build does not read, and bring
/// an older version's metadata to the current form.
///
/// The version is checked first, by [`parse_metadata_of_a_read_version`],
/// then the format and metric. From version 4 the `chunk_layout` legend must
/// be exactly the one [`chunk_layout`] gives for the file's scalar type; a
/// version 3 file has none, and is given that one. Everything else in a
/// version 3 file's metadata means what it means in version 4, and its
/// digests are verified against its own stored bytes.
pub(crate) fn parse_metadata(raw: &[u8]) -> Result<Metadata, KdfError> {
    let mut m = parse_metadata_of_a_read_version(raw)?;
    if m.format != "kdf" || m.metric != "squared_l2" {
        return Err(KdfError::InvalidFormat(
            "unsupported format or metric".into(),
        ));
    }
    let legend = chunk_layout(&m.scalar_type);
    if m.version < CHUNK_LAYOUT_VERSION {
        m.chunk_layout = Some(legend);
    } else if m.chunk_layout.is_none() {
        return Err(KdfError::InvalidFormat(format!(
            "a version {} index must have a chunk_layout",
            m.version
        )));
    } else if m.chunk_layout.as_ref() != Some(&legend) {
        return Err(KdfError::InvalidFormat(format!(
            "chunk_layout does not describe the layout of a {} chunk entry",
            m.scalar_type
        )));
    }
    Ok(m)
}

fn validate_metadata<S: KdfScalar>(
    m: &Metadata,
    h: &ContentHash,
    o: &KdfOpenOptions,
) -> Result<usize, KdfError> {
    if m.scalar_type != S::TYPE_NAME {
        return Err(KdfError::ScalarType {
            file: m.scalar_type.clone(),
            requested: S::TYPE_NAME,
        });
    }
    if m.dimension == 0 || m.trees.is_empty() || m.node_kinds != ["internal", "leaf"] {
        return Err(KdfError::InvalidFormat(
            "invalid dimension, tree count, or node legend".into(),
        ));
    }
    if !matches!(m.feature_source.as_str(), "none" | "sift_files") {
        return Err(KdfError::InvalidFormat("unsupported feature source".into()));
    }
    if m.feature_source == "sift_files" && (S::TYPE_NAME != "uint8" || m.dimension != 128) {
        return Err(KdfError::InvalidFormat(
            "SIFT references require unchanged 128-D uint8 descriptors".into(),
        ));
    }
    if m.descriptor_block_rows == 0 {
        return Err(KdfError::InvalidFormat(
            "descriptor_block_rows must be positive".into(),
        ));
    }
    if m.target_chunk_bytes == 0 {
        return Err(KdfError::InvalidFormat(
            "target_chunk_bytes must be positive".into(),
        ));
    }
    // Each field is checked on its own: one of them in a generic file would
    // otherwise pass, and every reader of the origins takes `origin_block_rows`
    // to mean that the file has them.
    let sift = m.feature_source == "sift_files";
    if m.origin_block_rows.is_some() != sift || m.workspace.is_some() != sift {
        return Err(KdfError::InvalidFormat(format!(
            "invalid SIFT source metadata: origin_block_rows and workspace must both be {} \
             when feature_source is {:?}",
            if sift { "present" } else { "absent" },
            m.feature_source
        )));
    }
    if m.origin_block_rows == Some(0) {
        return Err(KdfError::InvalidFormat(
            "invalid SIFT source metadata: origin_block_rows must be positive".into(),
        ));
    }
    let mut largest = 0usize;
    for (ti, tree) in m.trees.iter().enumerate() {
        if m.feature_count == 0 {
            if tree.root.is_some() || !tree.chunks.is_empty() {
                return Err(KdfError::InvalidFormat(
                    "empty forest contains tree data".into(),
                ));
            }
        } else if tree.root != Some([0, 0]) || tree.chunks.is_empty() {
            return Err(KdfError::InvalidFormat(
                "nonempty tree root must be chunk 0 node 0".into(),
            ));
        }
        for c in &tree.chunks {
            if c.node_count == 0 {
                return Err(KdfError::InvalidFormat("empty chunk".into()));
            }
            let scalar = std::mem::size_of::<S>() as u64;
            let node_bytes = c.node_count as u64 * (NODE_COLUMNS as u64 * 4 + scalar);
            let feature_bytes = c.feature_count as u64 * 4;
            if c.decoded_bytes != node_bytes + feature_bytes {
                return Err(KdfError::InvalidFormat(
                    "declared chunk bytes disagree with its shape".into(),
                ));
            }
            let decoded = usize::try_from(c.decoded_bytes)
                .map_err(|_| KdfError::ResourceLimit("chunk size exceeds usize".into()))?;
            if decoded > o.max_chunk_bytes {
                return Err(KdfError::ResourceLimit(format!(
                    "declared chunk {decoded} exceeds max_chunk_bytes"
                )));
            }
            largest = largest.max(decoded);
        }
        // Every feature is in one leaf of the tree and no leaf is empty, so
        // the chunks' counts add up. A reader sizes a tree's nodes by their
        // declared count, which this bounds by the feature count.
        let features = u64::from(m.feature_count);
        let rows: u64 = tree.chunks.iter().map(|c| u64::from(c.feature_count)).sum();
        let nodes: u64 = tree.chunks.iter().map(|c| u64::from(c.node_count)).sum();
        if rows != features || nodes > (2 * features).saturating_sub(1) {
            return Err(KdfError::InvalidFormat(format!(
                "the chunks of tree {ti} declare {rows} feature IDs and {nodes} nodes, which \
                 cannot be a tree over {features} features"
            )));
        }
    }
    let row_bytes = m.dimension as usize * std::mem::size_of::<S>();
    let descriptor_rows = (m.descriptor_block_rows as usize).min(m.feature_count as usize);
    largest = largest.max(descriptor_rows * row_bytes);
    if m.feature_source == "sift_files" {
        largest = largest.max(descriptor_rows * std::mem::size_of::<FeatureGeometry>());
    }
    if let Some(q) = m.origin_block_rows {
        largest = largest.max((q as usize).min(m.feature_count as usize) * 8);
    }
    if largest > o.max_chunk_bytes {
        return Err(KdfError::ResourceLimit(format!(
            "declared cache item {largest} exceeds max_chunk_bytes"
        )));
    }
    if largest > o.cache_bytes || largest > o.max_in_flight_bytes {
        return Err(KdfError::ResourceLimit(format!(
            "largest declared item {largest} does not fit cache/in-flight limits"
        )));
    }
    validate_hash_shape(h, m)?;
    Ok(largest)
}

/// Check the integrity directory against what the metadata says the file holds.
///
/// There is one digest per section and the set of sections is decided by the
/// feature source, so this is a presence test and a syntax test. Nothing here
/// counts digests against blocks or chunks: the directory's size does not depend
/// on the corpus.
fn validate_hash_shape(h: &ContentHash, m: &Metadata) -> Result<(), KdfError> {
    let sift = m.feature_source == "sift_files";
    if [&h.images_xxh128, &h.origins_xxh128, &h.geometry_xxh128]
        .iter()
        .any(|digest| digest.is_some() != sift)
    {
        return Err(KdfError::InvalidFormat(
            "source hash fields mismatch feature source".into(),
        ));
    }
    for s in [
        &h.metadata_xxh128,
        &h.content_xxh128,
        &h.storage_rows_xxh128,
        &h.descriptors_xxh128,
        &h.trees_xxh128,
    ]
    .into_iter()
    .chain(h.images_xxh128.iter())
    .chain(h.origins_xxh128.iter())
    .chain(h.geometry_xxh128.iter())
    {
        parse_hash(s)?;
    }
    // The whole-file digest is a fold over the section digests, so a directory
    // that disagrees with itself is caught here, before a byte of payload is
    // read. What it does not say is whether either matches the data; that is
    // `verify_content`'s question.
    if format_hash(compose_content_hash(h)?) != h.content_xxh128 {
        return Err(KdfError::Integrity(
            "whole-file digest composition mismatch".into(),
        ));
    }
    Ok(())
}

/// Fold an integrity directory's section digests in the order the format fixes.
pub(crate) fn compose_content_hash(h: &ContentHash) -> Result<u128, KdfError> {
    let mut sections = sfmtool_archive_io::SectionDigests::new();
    for s in [Some(&h.metadata_xxh128), h.images_xxh128.as_ref()]
        .into_iter()
        .chain([
            h.origins_xxh128.as_ref(),
            Some(&h.storage_rows_xxh128),
            Some(&h.descriptors_xxh128),
            h.geometry_xxh128.as_ref(),
            Some(&h.trees_xxh128),
        ])
        .flatten()
    {
        sections.push(parse_hash(s)?);
    }
    Ok(sections.finish())
}

/// Refuse an archive whose entries are not exactly the ones its metadata
/// implies, saying how many each has and naming one entry that differs.
///
/// The counts in the metadata are only declared: a few kilobytes can declare
/// `2^32 - 1` features in one-row origin blocks, whose entry names would not
/// fit in memory. So the names are made one at a time and looked up in the
/// archive's directory, which ends at the first missing one, at most one name
/// after as many as the archive has entries. A set of them is built only to
/// name an unexpected entry, when none is missing.
fn check_entry_set<S: KdfScalar>(
    m: &Metadata,
    image_count: Option<usize>,
    entries: &HashMap<String, u64>,
) -> Result<(), KdfError> {
    let missing = expected_entries::<S>(m, image_count).find(|name| !entries.contains_key(name));
    // The expected names are distinct, so with none missing the two sets are
    // equal exactly when their sizes are.
    let expected_count = expected_entry_count(m);
    if missing.is_none() && expected_count == entries.len() as u64 {
        return Ok(());
    }
    let difference = match missing {
        Some(name) => format!("{name:?} is missing"),
        None => {
            let expected: HashSet<String> = expected_entries::<S>(m, image_count).collect();
            // The smallest name, so that the message does not depend on the
            // map's order.
            let extra = entries
                .keys()
                .filter(|name| !expected.contains(*name))
                .min();
            format!("{:?} is unexpected", extra.map_or("", String::as_str))
        }
    };
    Err(KdfError::InvalidFormat(format!(
        "archive entry set mismatch: the metadata implies {expected_count} entries and the \
         archive has {}; {difference}",
        entries.len()
    )))
}

/// How many names [`expected_entries`] gives, by arithmetic on the metadata.
fn expected_entry_count(m: &Metadata) -> u64 {
    let features = u64::from(m.feature_count);
    let chunks: u64 = m.trees.iter().map(|tree| tree.chunks.len() as u64).sum();
    let sources = match m.origin_block_rows {
        // Four image entries, two of geometry, and two per origin block.
        Some(rows) => 6 + 2 * features.div_ceil(u64::from(rows)),
        None => 0,
    };
    // The metadata, the digests, the row map, the corpus and its offsets.
    5 + sources + chunks
}

/// The name of every entry the metadata implies, each once, made as it is
/// asked for.
fn expected_entries<S: KdfScalar>(
    m: &Metadata,
    image_count: Option<usize>,
) -> impl Iterator<Item = String> + '_ {
    let features = m.feature_count as usize;
    let offsets = features.div_ceil(m.descriptor_block_rows as usize) + 1;
    let fixed = [
        "metadata.json.zst".to_string(),
        "content_hash.json.zst".to_string(),
        format!("features/storage_rows.{features}.uint32.zst"),
        corpus_entry_name::<S>(features, m.dimension as usize),
        block_offsets_entry_name(offsets),
    ];
    let sources = image_count.into_iter().flat_map(move |count| {
        [
            "images/metadata.json.zst".to_string(),
            "images/names.json.zst".to_string(),
            format!("images/feature_tool_hashes.{count}.uint128.zst"),
            format!("images/sift_content_hashes.{count}.uint128.zst"),
            geometry_entry_name(features),
            geometry_block_offsets_entry_name(offsets),
        ]
    });
    let origins = m.origin_block_rows.into_iter().flat_map(move |rows| {
        let rows = rows as usize;
        (0..features.div_ceil(rows)).flat_map(move |b| {
            let r = rows.min(features - b * rows);
            [
                format!("origins/{b}/image_indexes.{r}.uint32.zst"),
                format!("origins/{b}/image_feature_indexes.{r}.uint32.zst"),
            ]
        })
    });
    let chunks = m.trees.iter().enumerate().flat_map(|(ti, tree)| {
        tree.chunks.iter().enumerate().map(move |(ci, chunk)| {
            chunk_entry_name::<S>(
                ti,
                ci,
                chunk.node_count as usize,
                chunk.feature_count as usize,
            )
        })
    });
    fixed
        .into_iter()
        .chain(sources)
        .chain(origins)
        .chain(chunks)
}

fn decode_nodes<S: KdfScalar>(
    m: &Metadata,
    tree: usize,
    columns: &[u32],
    splits: &[S],
    count: usize,
    features: usize,
) -> Result<Vec<DecodedNode<S>>, KdfError> {
    debug_assert_eq!(
        splits.len(),
        count,
        "caller validates the split array length"
    );
    let col = |c: usize, i: usize| columns[c * count + i];
    let mut out = Vec::with_capacity(count);
    let mut expected_start = 0usize;
    let total_nodes: usize = m.trees[tree]
        .chunks
        .iter()
        .map(|c| c.node_count as usize)
        .sum();
    for (i, &split) in splits.iter().enumerate().take(count) {
        match col(0, i) {
            0 => {
                let dim = col(2, i);
                if dim >= m.dimension as u32 || !split.is_finite() {
                    return Err(KdfError::InvalidFormat("invalid internal split".into()));
                }
                let address = |base: usize| -> Result<NodeAddress, KdfError> {
                    let a = NodeAddress {
                        chunk: col(base, i),
                        local: col(base + 1, i),
                        logical: col(base + 2, i),
                    };
                    let cm = m.trees[tree].chunks.get(a.chunk as usize).ok_or_else(|| {
                        KdfError::InvalidFormat("child chunk out of range".into())
                    })?;
                    if a.local >= cm.node_count || a.logical as usize >= total_nodes {
                        return Err(KdfError::InvalidFormat(
                            "child node/logical ID out of range".into(),
                        ));
                    }
                    Ok(a)
                };
                if col(9, i) != 0 {
                    return Err(KdfError::InvalidFormat(
                        "unused internal leaf_start is nonzero".into(),
                    ));
                }
                out.push(DecodedNode::Internal {
                    split_dimension: dim as u16,
                    split,
                    left: address(3)?,
                    right: address(6)?,
                });
            }
            1 => {
                if (2..9).any(|c| col(c, i) != 0)
                    || split.total_cmp(S::ZERO) != std::cmp::Ordering::Equal
                {
                    return Err(KdfError::InvalidFormat(
                        "unused leaf fields are nonzero".into(),
                    ));
                }
                let start = col(9, i) as usize;
                if start != expected_start {
                    return Err(KdfError::InvalidFormat(
                        "leaf starts are not contiguous in local node order".into(),
                    ));
                }
                let next = (i + 1..count)
                    .find(|&j| col(0, j) == 1)
                    .map_or(features, |j| col(9, j) as usize);
                if next <= start || next > features {
                    return Err(KdfError::InvalidFormat("invalid leaf range".into()));
                }
                expected_start = next;
                out.push(DecodedNode::Leaf {
                    start: start as u32,
                    len: (next - start) as u32,
                });
            }
            _ => return Err(KdfError::InvalidFormat("unknown node kind".into())),
        }
    }
    if expected_start != features {
        return Err(KdfError::InvalidFormat(
            "chunk feature rows are not fully owned by leaves".into(),
        ));
    }
    Ok(out)
}

/// The decoded bytes of the JSON entry `name`, of which neither the stored nor
/// the decoded length may exceed `limit`.
pub(crate) fn read_bounded_json_raw(
    archive: &mut ZipArchive<std::fs::File>,
    entries: &HashMap<String, u64>,
    name: &str,
    limit: usize,
) -> Result<Vec<u8>, KdfError> {
    let stored = read_stored_bytes(archive, entries, name, limit)?;
    decode_json_entry(name, &stored, limit)
}
fn read_exact_raw(
    archive: &mut ZipArchive<std::fs::File>,
    entries: &HashMap<String, u64>,
    name: &str,
    expected: usize,
    limit: usize,
) -> Result<Vec<u8>, KdfError> {
    read_exact_counted(archive, entries, name, expected, limit).map(|v| v.0)
}
/// The decoded bytes of the array entry `name`, which must be `expected` bytes
/// long, and its stored length, which may not exceed `limit`.
fn read_exact_counted(
    archive: &mut ZipArchive<std::fs::File>,
    entries: &HashMap<String, u64>,
    name: &str,
    expected: usize,
    limit: usize,
) -> Result<(Vec<u8>, u64), KdfError> {
    let stored = read_stored_bytes(archive, entries, name, limit)?;
    sfmtool_archive_io::check_one_zst_frame(name, &stored)?;
    let raw = decode_exactly(name, &stored, expected)?;
    Ok((raw, stored.len() as u64))
}
fn read_stored_bytes(
    archive: &mut ZipArchive<std::fs::File>,
    entries: &HashMap<String, u64>,
    name: &str,
    limit: usize,
) -> Result<Vec<u8>, KdfError> {
    let compressed_size = *entries
        .get(name)
        .ok_or_else(|| KdfError::InvalidFormat(format!("missing entry {name}")))?;
    if compressed_size > limit as u64 {
        return Err(KdfError::ResourceLimit(format!(
            "compressed entry {name} exceeds its resource limit"
        )));
    }
    let mut compressed = Vec::with_capacity(compressed_size as usize);
    archive.by_name(name)?.read_to_end(&mut compressed)?;
    Ok(compressed)
}

/// The elements `raw` holds. Every caller has checked the byte length against
/// the element count.
fn bytes_to_pod<T: bytemuck::Pod>(raw: &[u8]) -> Vec<T> {
    match bytemuck::try_cast_slice(raw) {
        Ok(v) => v.to_vec(),
        // `raw` is not aligned for `T`, as a decoded buffer need not be.
        Err(_) => {
            let mut out = vec![T::zeroed(); raw.len() / std::mem::size_of::<T>()];
            bytemuck::cast_slice_mut(&mut out).copy_from_slice(raw);
            out
        }
    }
}
/// Read the four `images/` entries of a file with SIFT sources, whose
/// `images/metadata.json.zst` decodes to `metadata_raw` and gives `count`
/// images, and check them: the names against the image name rule and each
/// other, and the section against its digest `images_xxh128`.
fn read_image_table(
    archive: &mut ZipArchive<std::fs::File>,
    entries: &HashMap<String, u64>,
    metadata_raw: &[u8],
    count: usize,
    images_xxh128: &str,
    options: &KdfOpenOptions,
) -> Result<KdfImageTable, KdfError> {
    let names_raw = read_bounded_json_raw(
        archive,
        entries,
        "images/names.json.zst",
        options.max_metadata_bytes,
    )?;
    let names: Vec<String> = serde_json::from_slice(&names_raw)?;
    if names.len() != count {
        return Err(KdfError::ShapeMismatch("image names count mismatch".into()));
    }
    sfmtool_archive_io::validate_image_names(&names).map_err(KdfError::InvalidFormat)?;
    sfmtool_archive_io::validate_unique_image_names(&names).map_err(KdfError::InvalidFormat)?;
    if names_raw
        .len()
        .checked_add(count.saturating_mul(32))
        .is_none_or(|v| v > options.max_metadata_bytes)
    {
        return Err(KdfError::ResourceLimit(
            "decoded image table exceeds max_metadata_bytes".into(),
        ));
    }
    let f_name = format!("images/feature_tool_hashes.{count}.uint128.zst");
    let s_name = format!("images/sift_content_hashes.{count}.uint128.zst");
    let mut read_hashes = |name: &str| {
        read_exact_raw(
            archive,
            entries,
            name,
            count * 16,
            options.max_compressed_bytes,
        )
    };
    let f_raw = read_hashes(&f_name)?;
    let s_raw = read_hashes(&s_name)?;
    let mut h = Xxh3::new();
    h.update(&f_raw);
    h.update(metadata_raw);
    h.update(&names_raw);
    h.update(&s_raw);
    if format_hash(h.digest128()) != images_xxh128 {
        return Err(KdfError::Integrity("images section hash mismatch".into()));
    }
    Ok(KdfImageTable {
        names,
        feature_tool_hashes: bytes_to_pod(&f_raw),
        sift_content_hashes: bytes_to_pod(&s_raw),
    })
}
fn validate_permutation(rows: &[u32], n: usize, what: &str) -> Result<(), KdfError> {
    let mut seen = vec![false; n];
    for &v in rows {
        let Some(slot) = seen.get_mut(v as usize) else {
            return Err(KdfError::InvalidFormat(format!(
                "{what} contains out-of-range row"
            )));
        };
        if std::mem::replace(slot, true) {
            return Err(KdfError::InvalidFormat(format!(
                "{what} contains a duplicate row"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod profiling;
