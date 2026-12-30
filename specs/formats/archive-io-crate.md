# The archive-io crate

`sfmtool-archive-io` is the Rust crate that reads and writes the
[archive container](archive-container.md) — the ZIP file of zstd-compressed JSON
and little-endian numeric entries, with XXH128 digests of the uncompressed bytes,
that `.sift`, `.matches`, `.sfmr`, `.camrig` and `.kdf` are built on. It provides
one entry's worth of work at a time: compress and store an entry, read one back
with its length checked, fold uncompressed bytes into a digest, and write a whole
file without leaving a partial one at its target. The format crates call it; it
knows none of their entry names, sections or rules. The on-disk contract it
implements is in [archive-container.md](archive-container.md); this document
covers the Rust interface and why it is shaped that way.

## Rust API

The primitives live in
[sfmtool-archive-io/src/lib.rs](../../crates/sfmtool-archive-io/src/lib.rs),
the workspace lookup in
[sfmtool-archive-io/src/workspace.rs](../../crates/sfmtool-archive-io/src/workspace.rs),
the opening of a file so that its errors name it in
[sfmtool-archive-io/src/archive_file.rs](../../crates/sfmtool-archive-io/src/archive_file.rs),
the image-name rule in
[sfmtool-archive-io/src/image_name.rs](../../crates/sfmtool-archive-io/src/image_name.rs),
the version check in
[sfmtool-archive-io/src/read_version.rs](../../crates/sfmtool-archive-io/src/read_version.rs),
the sensor-pose rule in
[sfmtool-archive-io/src/sensor_pose.rs](../../crates/sfmtool-archive-io/src/sensor_pose.rs),
and the conversion of older files' cameras in
[sfmtool-archive-io/src/stored_camera.rs](../../crates/sfmtool-archive-io/src/stored_camera.rs),
and the camera models with the check of a camera's parameters in
[sfmtool-archive-io/src/camera_model.rs](../../crates/sfmtool-archive-io/src/camera_model.rs).
The five archive format crates
([sfmtool-sift-format](../../crates/sfmtool-sift-format/),
[sfmtool-matches-format](../../crates/sfmtool-matches-format/),
[sfmtool-sfmr-format](../../crates/sfmtool-sfmr-format/),
[sfmtool-camrig-format](../../crates/sfmtool-camrig-format/),
[sfmtool-kdf-format](../../crates/sfmtool-kdf-format/)) build their readers,
writers and verifiers on them. The sixth,
[sfmtool-sfmr-patch-format](../../crates/sfmtool-sfmr-patch-format/), writes one
JSON text rather than an archive and uses `validate_image_name`,
`write_atomically`, `parse_hash`, `check_read_version`, `with_file` and
`impl_archive_file_error!`. Two other crates use only the hashing functions.
`sfmtool-core`'s in-memory reconstruction hash in
[reconstruction/edited.rs](../../crates/sfmtool-core/src/reconstruction/edited.rs)
calls `format_hash` so it spells a digest the way the files do, and both
`sfmtool-core` and `sfm-explorer` call `parse_hash_bytes` to compare a `.sift`
file's recorded digests with the 16-byte digest columns of a `.sfmr` or `.kdf`
file. `sfmtool-colmap` uses the [image name order](#image-name-order), and
`sfmtool-core` re-exports it and `find_workspace_for_path` from
`sfmtool_core::workspace`, which is how the `sfmtool.workspace` bindings reach
them. There are no other Python bindings: Python reaches these bytes through
each format's own binding.

The zstd level is passed in by each format's writer: `write_sift`,
`write_matches` and `write_camrig` take it as an argument, `.sfmr` carries it on
`WriteOptions` and `.kdf` on `KdfWriteOptions`, both defaulting to 3. The Python
bindings default to 3 as well, except `.sift`'s, which defaults to 5.

```rust
/// Errors from archive I/O. Each format crate converts this into its own
/// public error type, so callers of `read_sfmr` / `write_matches` / … never
/// see it.
pub enum ArchiveIoError { Io(..), Zip(..), Json(..), InvalidFormat(String), ShapeMismatch(String) }

// The `workspace` object that `.sfmr` and `.matches` metadata embed;
// those two format crates re-export both types.
pub struct WorkspaceMetadata { pub absolute_path: String, pub relative_path: String,
                               pub contents: WorkspaceContents }
pub struct WorkspaceContents { pub feature_tool: String, pub feature_type: String,
                               pub feature_options: serde_json::Value,
                               pub feature_prefix_dir: String }

// How a reader finds the workspace a file records (src/workspace.rs).
pub const WORKSPACE_MARKER: &str = ".sfm-workspace.json";
pub fn resolve_workspace_dir(file: &Path, relative_path: &str, absolute_path: &str)
    -> Option<PathBuf>;
pub fn find_workspace_for_path(path: &Path) -> Option<PathBuf>;  // the upward search

// The rule an image name obeys (src/image_name.rs): the reason one is refused,
// and the first refused name of a list with its index; and the first name of
// a list that repeats an earlier one, for a format that holds each image once.
pub fn validate_image_name(name: &str) -> Result<(), String>;
pub fn validate_image_names<S: AsRef<str>>(names: &[S]) -> Result<(), String>;
pub fn validate_unique_image_names<S: AsRef<str>>(names: &[S]) -> Result<(), String>;

// The image name order (src/image_name.rs): the byte range of a file name's
// number, a name split at it, two names compared, and the indexes of a list
// in the order.
pub fn file_number_span(file_name: &str) -> Option<Range<usize>>;
pub struct ImageNameParts<'a> { pub prefix: &'a str, pub number: Option<&'a str>,
                                pub suffix: &'a str }
pub fn image_name_parts(name: &str) -> ImageNameParts<'_>;
pub fn compare_image_names(a: &str, b: &str) -> Ordering;
pub fn image_name_order<S: AsRef<str>>(names: &[S]) -> Vec<usize>;

// Entry names: an entry name's stem, its path up to the first `.` of its
// last component, and each archive name that has the stem of an expected
// name but is not that name, paired with it. `.sfmr` and `.matches` refuse
// such a name, so each entry they define appears once, under the name its
// metadata gives; only names are compared, so no entry is decompressed.
pub fn entry_stem(name: &str) -> &str;
pub fn misnamed_entries<'n, 'e>(expected: &'e [String],
    names: impl IntoIterator<Item = &'n str>) -> Vec<(&'n str, &'e str)>;

// Whole-file content identity: push section digests in format-defined order.
pub struct SectionDigests { /* streaming XXH128 hasher */ }
impl SectionDigests {
    pub fn new() -> Self;
    pub fn push(&mut self, digest: u128);
    pub fn push_bytes(&mut self, uncompressed_entry: &[u8]);
    pub fn finish(self) -> u128;
}

// Reading
pub fn read_zst_entry<R: Read + Seek>(archive: &mut ZipArchive<R>, name: &str)
    -> Result<Vec<u8>, ArchiveIoError>;
pub fn read_json_entry<R: Read + Seek, T: DeserializeOwned>(archive: &mut ZipArchive<R>, name: &str)
    -> Result<T, ArchiveIoError>;
pub fn read_binary_array<R: Read + Seek, T: bytemuck::Pod>(
    archive: &mut ZipArchive<R>, name: &str, expected_len: usize)
    -> Result<Vec<T>, ArchiveIoError>;
pub fn read_uint128_array<R: Read + Seek>(archive: &mut ZipArchive<R>, name: &str, count: usize)
    -> Result<Vec<[u8; 16]>, ArchiveIoError>;
// The one-frame rule of a `.zst` entry, which every reader above applies and
// the `.kdf` crate calls before it decodes a `.zst` entry itself.
pub fn check_one_zst_frame(name: &str, stored: &[u8]) -> Result<(), ArchiveIoError>;
// The same rule for one block of a `.frames` entry, which the `.kdf` crate
// calls before it decodes a corpus block.
pub fn check_one_block_frame(block: &str, stored: &[u8]) -> Result<(), ArchiveIoError>;

// Reading a whole archive: one sequential pass, then parallel decompression
pub struct DecodedEntries { /* … */ }
impl DecodedEntries {
    pub fn read_all<R: Read + Seek>(archive: &mut ZipArchive<R>) -> Result<Self, ArchiveIoError>;
    pub fn zst_entry(&self, name: &str) -> Result<&[u8], ArchiveIoError>;
    pub fn json_entry<T: DeserializeOwned>(&self, name: &str) -> Result<T, ArchiveIoError>;
    pub fn binary_array<T: bytemuck::Pod>(&self, name: &str, expected_len: usize)
        -> Result<Vec<T>, ArchiveIoError>;
    pub fn uint128_array(&self, name: &str, count: usize)
        -> Result<Vec<[u8; 16]>, ArchiveIoError>;
}

// Raw buffer reinterpretation, for verifiers working from bytes they hashed
pub fn raw_to_u32(raw: &[u8]) -> Cow<'_, [u32]>;
pub fn raw_to_f32(raw: &[u8]) -> Cow<'_, [f32]>;
pub fn raw_to_f64(raw: &[u8]) -> Cow<'_, [f64]>;

// A caller's array in row-major order, whatever its layout: borrowed when it is
// in standard layout, copied otherwise
pub fn row_major_elements<A: Clone, S: Data<Elem = A>, D: Dimension>(
    array: &ArrayBase<S, D>) -> Cow<'_, [A]>;
pub fn row_major_bytes<A: bytemuck::NoUninit, S: Data<Elem = A>, D: Dimension>(
    array: &ArrayBase<S, D>) -> Cow<'_, [u8]>;           // what a binary entry stores

// Writing
pub fn zstd_compress(data: &[u8], level: i32) -> Result<Vec<u8>, ArchiveIoError>;
pub fn canonical_json_bytes<T: Serialize + ?Sized>(value: &T)
    -> serde_json::Result<Vec<u8>>;                       // stored JSON: every map's keys sorted
pub fn json_entry_bytes(value: &impl Serialize) -> Result<Vec<u8>, ArchiveIoError>;
                                                              // the bytes write_json_entry stores
pub fn write_json_entry<W: Write + Seek>(
    zip: &mut ZipWriter<W>, name: &str, value: &impl Serialize, zstd_level: i32)
    -> Result<Vec<u8>, ArchiveIoError>;                       // returns the uncompressed JSON
pub fn write_binary_entry<W: Write + Seek>(
    zip: &mut ZipWriter<W>, name: &str, data: &[u8], zstd_level: i32)
    -> Result<(), ArchiveIoError>;
pub fn write_binary_entry_hashed<W: Write + Seek>(
    zip: &mut ZipWriter<W>, name: &str, data: &[u8], zstd_level: i32, hasher: &mut Xxh3)
    -> Result<(), ArchiveIoError>;
pub fn write_atomically<T, E: From<std::io::Error>, F: FnOnce(&mut File) -> Result<T, E>>(
    path: &Path, write: F) -> Result<T, E>;

// Hashing
pub fn format_hash(digest: u128) -> String;                   // 32-char lowercase hex
pub fn parse_hash(hex: &str) -> Result<u128, HashParseError>; // inverse of format_hash
pub fn parse_hash_bytes(hex: &str) -> Result<[u8; 16], HashParseError>;
                                                              // byte i = hex pair [2i, 2i+2)
pub struct HashParseError;                                    // not 32 lowercase hex digits
```

**A file's workspace is found by one rule.** `resolve_workspace_dir` takes the
`relative_path` and `absolute_path` a file records and tries, in order, the
relative path joined to the file's directory (both resolved to their real
locations), the absolute path, and the nearest directory at or above the file's
directory (`find_workspace_for_path`). A candidate counts only when it holds
`WORKSPACE_MARKER`; one that exists without it is skipped, and an empty path is
skipped as none recorded.
`None` means no step found one, and each caller turns that into its own error.
The `.sfmr` reader (`resolve_workspace_dir` in `sfmtool-sfmr-format`), the
`.matches` reader (`resolve_workspace_dir` in `sfmtool-matches-format`) and the
`.kdf` source verification all call it, so they cannot disagree about which
directory a file names. The paths are arguments rather than a
`WorkspaceMetadata` because `.kdf` records them in a type of its own.

**The upward search walks the path as given.** `find_workspace_for_path` makes
its path absolute against the current directory, so a relative path or a bare
file name is searched above the current directory, and walks up it as written,
keeping `..` (the parent of `ws/colmap/..` is `ws/colmap`) and without
resolving links: a directory reached through a link belongs to the workspace
around the link, and the directory returned is an ancestor of the absolute path
given. A file or a path that does not exist yet holds no marker, so either
finds the directory its parent would. Commands use it, through
`sfmtool_core::workspace` and the `sfmtool.workspace` binding, to find the
workspace of an input path that records none, so a recorded file and an input
path find their workspace by one rule.

**An entry is decompressed into a buffer of its known size.** Each zstd frame
`zstd_compress` writes records its decompressed size in its header, and a
format's metadata says how many bytes each binary entry holds. When an entry
has at least one stored byte, every frame of it records a size and needs a
window the stream decoder accepts (at most 2^27 + 1 bytes, zstd's default
limit; a single-segment frame's window is its content size, any other frame's
comes from its window descriptor), the total is at most 32,768 times the
stored size (no zstd data expands further: a 4-byte RLE block is at most
128 KiB), and it equals the size the caller expects
(`read_binary_array` and `read_uint128_array` pass the element count times the
element size; `read_zst_entry` and `DecodedEntries` pass none), the frames are
decompressed in one call into a buffer reserved at that size, and the result is
kept only if it is exactly that long. Otherwise, and whenever that call fails,
the entry is decoded as a stream into a growing buffer, as it would be without
the size. That second path is where every error comes from, so a size that lies
changes no value and no error message: it costs at most one reservation,
bounded by the stored size and by what the caller's metadata says, and a
reservation that cannot be made is skipped rather than aborting. The stored
bytes, by `read_zst_entry` and `DecodedEntries` alike, are read into a buffer
reserved at the entry's recorded size, capped at the offset of the ZIP's
central directory, which the entry lies before.

**A `.zst` entry is one frame.** Before decoding an entry, every reader
checks with `check_one_zst_frame` that its stored bytes are exactly one zstd
frame, and refuses any other entry with an `InvalidFormat` error naming it:
two frames, or a skippable frame before, after or instead of the frame
([archive-container.md § An entry is zstandard frames](archive-container.md#an-entry-is-zstandard-frames-and-its-suffix-says-how-many)).
Bytes whose first frame does not parse are left to the decoder, so a damaged
entry keeps the stream path's error. `check_one_block_frame` applies the same
rule to the byte range of one block of a `.frames` entry, which this crate
does not read itself, and names the block in its `InvalidFormat` error.

**Hash strings are parsed strictly.** `parse_hash` accepts exactly 32
characters from `0-9a-f` and nothing else: no uppercase, no sign, no other
length. Every writer (`format_hash` in Rust, `hexdigest()` in Python) produces
lowercase, and every verifier compares the stored string with `format_hash`'s
spelling, so a looser parser would only accept strings that no file holds and
that verification would reject anyway. `parse_hash_bytes` returns the digest's
16 bytes most significant first, the order a digest column stores and the byte
string Python's `bytes.fromhex` gives for the same text. `HashParseError` carries
no detail; each caller maps it into its own error type and names the field.

**Why this shape.** The surface is entry-at-a-time rather than a
"Container" object with an entry table — even `DecodedEntries`, which holds a
whole file, is keyed by name and knows no schema — because the five formats disagree about
almost everything above the entry: which entries exist, whether one is optional,
what a section is, what the metadata means. What they genuinely share is one
entry's worth of work — compress it, store it, fold it into a hash — so that is
what the crate owns. Pushing the entry table up here would mean a schema
description language, and every format crate would then be a client of it rather
than of a few functions.

**A write never leaves a partial file at its target.** `write_atomically` is the
one piece of the writing surface that is not entry-at-a-time, and every format's
`write_*` entry point goes through it. It creates `<file name>.tmp<hex>` in the
**target's own directory**, hands the handle to the closure that streams the
whole archive, flushes and syncs it, and only then renames it over the target;
the temporary file is in that directory rather than a system temp one so the last
step is a rename on one filesystem rather than a copy across two, and `rename`
replaces an existing target on every platform this builds for. Any failure, a
panic unwinding out of the closure included, removes the temporary file and
leaves the target exactly as it was. A **missing parent directory is an error**,
as it is for a direct write: whether a path inside one should bring it into
existence is a decision about what that path means, and it stays with the format
crate, some of which create the parent first and some of which deliberately do
not. The reason it is here rather than in one
format crate is that the situation is every format's: a writer's target is often
the only copy of what it is replacing, and a plain `File::create` truncates that
copy at the moment it opens it, so a failure part-way through leaves a partial
archive where the original was. The in-memory hashing path, which serialises into
a buffer to compute a content hash without writing anything, does not go through
it and is unaffected.

`SectionDigests` handles only the final fold: `push` appends a section's digest
as 16 big-endian bytes, `push_bytes` first hashes an entry's uncompressed bytes
for one-entry sections, and `finish` returns XXH128 over that stream. The format
still decides which sections exist and their order. For example, a format with
metadata and an optional images section calls `push_bytes(&metadata_raw)`, then
`push(images_digest)` only when images are present, then `finish()`.

Three consequences of the entry-at-a-time choice are visible in the signatures:

- **The caller owns the hasher.** `write_binary_entry_hashed` takes
  `&mut Xxh3` and updates it with the uncompressed bytes; it does not decide what
  a section is or when a digest is finished. The alternative — a section object
  that opened and closed sections — would have to model optional sections and
  per-format ordering, which is exactly the part that differs.
- **Write and hash are one call.** They are separable (`write_binary_entry` plus
  a manual `hasher.update`) and the JSON path is separate by necessity, but the
  binary path pairs them so an entry cannot be written and left out of the hash,
  or hashed in an order that does not match the write order.
- **JSON writing returns bytes, binary writing does not.**
  `write_json_entry` serializes fresh bytes the caller has no other handle on and
  hands them back for hashing; a binary entry's bytes are the caller's own buffer
  — a whole column of positions, thumbnails or patch bitmaps — so returning a
  copy would double the peak memory of a large write for nothing.

**A writer reads a caller's array in row-major order, whatever its layout.**
The format crates' data structs hold public `ndarray` arrays, and a Rust caller
can hand one in any layout: column-major from `reversed_axes()`, with a
negative stride, or every other row of a larger buffer. `as_slice()` is `None`
for each of those, so a writer that unwrapped it would panic on valid input.
`row_major_bytes` gives the bytes a binary entry stores and a section hash
covers, and `row_major_elements` the typed values a writer checks before it
writes. Both borrow an array in standard layout, which is every array a reader
builds and nearly every one a caller does, and copy only the others, so a
standard-layout write costs nothing extra. They are here because the `.sift`,
`.sfmr`, `.matches` and `.camrig` writers all need them.

### Naming the file in an error

A reader or verifier that takes a path opens the file with one of two
functions, so that an error of opening it, or of the read, names the file:

```rust
/// Open the ZIP archive at `path` and run `read` on it.
pub fn with_archive<T, E: ArchiveFileError + From<ArchiveIoError>>(
    path: &Path, read: impl FnOnce(&mut ZipArchive<File>) -> Result<T, E>) -> Result<T, E>;
/// The same for a reader that needs the file itself, or whose file is no archive.
pub fn with_file<T, E: ArchiveFileError>(
    path: &Path, read: impl FnOnce(File) -> Result<T, E>) -> Result<T, E>;

pub trait ArchiveFileError: Sized {
    fn from_file_io(operation: &'static str, path: &Path, source: std::io::Error) -> Self;
    fn in_file(self, path: &Path) -> Self;
}
```

`impl_archive_file_error!(MyError, kept: VersionNoLongerRead, kept: Cancelled)`
implements the trait for a format crate's error enum, and gives the enum
`in_file` as a method of its own. `in_file` turns an `Io` into `IoPath`, whose
message is `Failed to read file 'PATH': …`, and puts any other variant inside
`InFile`, whose message is `Failed to read 'PATH': …`. It returns `IoPath`,
`InFile` and each variant given as `kept:` as they are: one whose message names
its file already, or one that is not about the file, such as a cancel. So the
message names the file once however many callers pass the error on through
`in_file`, and a caller prints a reader's error without adding the path.

`SfmrError::reason` and `SiftError::reason` give the message without the path: what is
wrong with the file, for a report that lists the path beside each reason.
[`sfm ws clean`](../cli/workspace/ws-clean-command.md)'s report takes its reasons from
them.

`.kdf` opens a `KdfFile` that reads its blocks later, so the handle keeps the
path and names the file in the errors of those reads itself. `.sfmr-patch.json`
is one JSON text, so its readers and verifier use `with_file`, and its error
enum, which has no `Zip` and no `ShapeMismatch`, needs no conversion from
`ArchiveIoError`; `parse_sfmr_patch` takes a text and has no file to name.

A verifier's list of reasons does not name the file, except for a version no
longer read, since it is an answer about the path the caller gave.

### Versions a reader reads

Each of the six formats has a current version and an oldest version read
([format-versions.md § Where the versions are](format-versions.md#where-the-versions-are)),
and every reader and verifier checks a file's version against them with one
function:

```rust
/// Check that a reader whose oldest version read is `OLDEST` and whose current
/// version is `CURRENT` reads a file of `version`.
pub fn check_read_version<const OLDEST: u32, const CURRENT: u32>(version: u64)
    -> Result<(), VersionRefusal>;

pub enum VersionRefusal {
    NoLongerRead { version: u32 },  // from 1 to OLDEST - 1
    Unsupported,                    // 0, or above CURRENT
}

// The messages that `.sfmr`, `.matches`, `.sift` and `.camrig` word alike.
// `format` is the extension, such as ".sfmr".
pub fn unsupported_version_message(format: &str, version: u64, oldest: u32, current: u32)
    -> String;
pub fn version_no_longer_read_message(path: &Path, format: &str, version: u32, oldest: u32,
    last_release: &str) -> String;
// The second without the path: "it is a version 15 .sfmr file, …".
pub fn version_no_longer_read_reason(format: &str, version: u32, oldest: u32,
    last_release: &str) -> String;
```

The two bounds are const parameters because each is a constant of a format
crate: one whose constants break `1 <= OLDEST <= CURRENT` does not compile
(`cargo build` and `cargo test` report it; `cargo check` does not). The version
is a `u64`, as a JSON number is read, so a version from 2^32 to 2^64 - 1, too
large for the `u32` a format holds, is refused as unsupported, by its own
number.

The function returns a reason and not an error, because the formats differ in
what they do with it. `.sfmr`, `.matches`, `.sift` and `.camrig` return
`VersionNoLongerRead` for the first reason and `InvalidFormat` for the second,
with the messages above. `CamRigMetadata::validate`, which checks a value that
has no file to name, gives the unsupported message for both. `.kdf` gives one
message of its own for both, which says to rebuild the index, since no release
has read a `.kdf` version below its oldest version read. `.sfmr-patch.json` has
one version, which its message names alone.

### Image name order

The **image name order** is the order of every list of image names that sfmtool
sorts by name and then indexes: the images of a reconstruction read from a
COLMAP binary model or a `pycolmap.Reconstruction`, the images of a `.matches`
file read from a COLMAP database, written by `sfm match --cluster` or by
`sfm match --merge`, the sequence `sfm match --flow` runs along, the
neighbours `sfm match --sequential` pairs, and the frame numbers `sfm pano2rig`
gives panoramas. It keeps a video's frames in sequence when their numbers
outgrow the zero padding of their names, which plain name order does not:
`frame_9999.jpg`, `frame_10000.jpg` and `frame_10166.jpg` come in that order,
where plain order puts `frame_10000.jpg` and `frame_10166.jpg` before
`frame_1018.jpg` and `frame_9999.jpg`.

`compare_image_names` compares two names and `image_name_order` returns the
indexes of a list of names in the order, as `argsort` does. A name splits into
three parts at its **file number**, the digits `file_number_span` finds in its
last `/`-separated component: the **prefix** before the number, the directories
included, the number, and the **suffix** after it. Names compare by prefix, then
by the number's value, then by suffix, and the names those leave equal, such as
`f_01.jpg` and `f_1.jpg`, by the whole name. A name with no file number is its
own prefix, with no number and an empty suffix. `image_name_parts` gives the
split, the number as the name writes it, so a caller that groups names by these
parts, such as the sequence a new image of a reconstruction belongs to
([../core/reconstruction/add-images.md](../core/reconstruction/add-images.md#the-camera-rule)),
reads the same digits as the order. Text compares by Unicode code
point, which is the byte order of UTF-8 and the order of Python's `str`
comparison. So:

- the images of one directory stay together, the directories in their plain
  order, since the prefix holds the directory;
- names without a number keep their plain order among themselves;
- a name with no number comes before every numbered name whose prefix equals it
  (`f_` before `f_1.jpg`);
- the order is total and deterministic, since the last part compared is the
  whole name: two names compare equal only when they are the same name.

The order compares whole keys, never plain order for some pairs and number
order for others: a comparison that mixed them would not be transitive
(`f_9.jpg` before `f_10.jpg` by number, `f_10.jpg` before `f_5x.jpg` and
`f_5x.jpg` before `f_9.jpg` by plain order).

**The file number** is the ASCII digits at the end of the name's stem, either in
parentheses or directly before the end of the stem; parenthesized digits take
precedence, so `file123(456).jpg` has the number `456`. The stem is the name up
to its last `.`, or the whole name when it has no `.` or holds only dots before
its last one (`.hidden`), as Python's `PurePath.stem` takes it. A stem that
ends in `)` has a number only when it ends in `(`, digits and `)`, and a stem
that ends in anything else but a digit has none. It is the number every
command that selects images by number reads, through the `sfmtool.workspace`
bindings `number_from_filename` and `file_number_span`, so the order and `-r`
agree on which digits are a file's number.

No reader checks that a file's image names are in this order, and no format
requires it: a file lists its images in whatever order its writer chose, and a
file written in plain name order reads as it did. The order is here, beside the
image-name rule, because the two COLMAP readers in `sfmtool-colmap` need
it and that crate depends on no crate above this one; `sfmtool-core`
re-exports it for the bindings.

### Cameras of older files

`.sfmr` and `.camrig` each store a camera as a model name and a map of named
parameters, and both changed two models at one version, to agree with COLMAP:
`EQUIDISTANT_FISHEYE` became `SIMPLE_FISHEYE`, and `EQUIRECTANGULAR` lost its
four parameters and became the full panorama of the camera's image size, at
`.sfmr` version 21 ([sfmr-file-format.md § Format
versions](sfmr-file-format.md#format-versions)) and `.camrig` version 3
([camrig-file-format.md § Format
versions](camrig-file-format.md#format-versions)). The two functions here hold
both conversions once, and each format crate holds the version at which its
files changed and decides which function applies:

```rust
/// Bring one camera of an older file to its current model and parameters; any
/// other camera stays. A panorama of part of the sphere is an error naming the
/// camera, by its index `camera`.
pub fn convert_former_camera(
    camera: usize,
    model: &mut String,
    width: u32,
    height: u32,
    parameters: &mut BTreeMap<String, f64>,
) -> Result<(), String>;

/// The first of a file's cameras that has the former name, or that
/// `check_camera_parameters` refuses, is an error naming the camera. Each item
/// is a camera's model, width, height and parameters.
pub fn validate_stored_cameras<'a>(
    cameras: impl IntoIterator<Item = (&'a str, u32, u32, &'a BTreeMap<String, f64>)>,
) -> Result<(), String>;
```

The four values describe the full sphere when no pixel of the image moves by more
than 0.01 px between the two cameras. Values computed from the size in `f64`, in
any order, are within about `1e-12` of it, and ones printed to four decimals
within about `0.0002` px, while a panorama that leaves out one row or column of
the sphere moves some pixel by half a pixel or more.

A reader calls the first on the cameras of a file below that version, and the
reader, writer and verifier call the second on the cameras of every file, those
of an older one once they are converted.

### Camera models and their parameters

Both formats, the COLMAP binary reader and the camera type of `sfmtool-core`
refuse a camera whose parameters are not its model's, so the table of models
and the check are here, the lowest crate that all of them depend on, in
[camera_model.rs](../../crates/sfmtool-archive-io/src/camera_model.rs):

```rust
/// Expand `$callback! { fixed_arity { … } custom { … } }` with the table of
/// every camera model.
macro_rules! with_camera_models { … }

/// Check that `parameters` holds exactly the parameters of `model`, each with a
/// value the model can use.
pub fn check_camera_parameters(
    model: &str,
    width: u32,
    height: u32,
    parameters: &BTreeMap<String, f64>,
) -> Result<(), CameraParameterError>;
```

The rules are those of [sfmr-file-format.md §
Cameras](sfmr-file-format.md#4-cameras-camerasmetadatajsonzst).
`CameraParameterError` says which one is broken and names the model and the
parameter; a caller adds which camera it is. The crate also exports
`FIXED_ARITY_CAMERA_MODELS`, the models whose parameters are a fixed list with
their names, and `MIN_BSPLINE_COEFFS`. The table is a macro rather than a
`const` because `sfmtool-core` expands it against its `CameraModel` enum, so
that the compiler checks the two against each other
([camera-model-registry.md](../core/camera/camera-model-registry.md#the-registry)).

### Sensor poses

`.sfmr` and `.camrig` each store a rig's `sensor_from_rig` poses as a column of
WXYZ quaternions and one of translations, under one rule: every component is
finite, and each quaternion's norm is within `1e-6` of 1. The reader, writer
and verifier of both formats check it through two functions, one per column:

```rust
/// The first row that is not finite, or not of unit length, is an error naming
/// it as `sensor` does.
pub fn validate_sensor_quaternions(
    quaternions_wxyz: ArrayView2<'_, f64>,
    sensor: impl Fn(usize) -> String,
) -> Result<(), String>;

/// The first row that is not finite is an error naming it as `sensor` does.
pub fn validate_sensor_translations(
    translations_xyz: ArrayView2<'_, f64>,
    sensor: impl Fn(usize) -> String,
) -> Result<(), String>;
```

The caller names the sensor because the formats know different things of it:
a `.camrig` sensor has an index, and a `.sfmr` one a name and a rig as well.
The rule does not cover the image poses of a `.sfmr`: an image whose pose is
not finite is one that has no pose.

### Reading a whole archive

A read that consumes most of a file goes through `DecodedEntries` instead of
asking for entries one at a time. `read_all` walks the ZIP once, collecting each
entry's stored bytes in archive order, and then expands the zstd frames — which
are independent of one another — in parallel; the typed accessors serve the
resulting buffers by name. They mirror `read_json_entry`, `read_binary_array`
and `read_uint128_array` and share their conversion and length checks, so the
two paths return the same values and the same errors, down to the entry name in
the message and the `Zip` `FileNotFound` for an entry the archive does not hold.
An optional entry is therefore still just an entry a format crate does not ask
for. `read_where` reads only the entries whose names a predicate accepts, and
neither decompresses nor holds the rest, so a format crate that passes the
names its format defines reads a file holding an unknown entry as if the entry
were absent, whatever bytes it holds.

This is a separate entry point rather than a change of behaviour inside
`read_zst_entry` so that the parallel region is something a format crate opts
into. A crate whose read path is a handful of small entries, or one called from
inside a caller's own parallel region, keeps the sequential readers and pays
nothing. [sfmtool-matches-format](../../crates/sfmtool-matches-format/)'s
[`read_matches`](../../crates/sfmtool-matches-format/src/read.rs) is the caller:
its sections between them consume every entry the format defines, and its largest
columns are tens of megabytes. It reads through `read_where`, leaving out every
entry whose stem the `.matches` format does not define.

The batch holds the whole decompressed file at once, where the sequential
readers hold one entry at a time. That is the cost of the shape and the reason
it is opt-in.

Errors are one enum rather than `Result<_, String>` so each format crate can map
variant to variant into its own public error (`SfmrError`, `MatchesError`,
`SiftError`, `CamRigError`, `KdfError`) and keep `ArchiveIoError` out of its public API.
Each of the five has the variants `Io`, `Zip`, `Json`, `InvalidFormat` and
`ShapeMismatch` with the same meaning, and gets its conversion from the one
macro `impl_from_archive_io_error!(MyError)`, which maps each `ArchiveIoError`
variant to the variant of the same name. The Python bindings rely on that
sharing to raise one exception class per variant
([python-bindings.md](../python-bindings.md#format-errors)).

**`InvalidFormat` is about the data, never about the machine.** Any bytes can be
compressed, so an error `zstd_compress` gets from zstd is an `Io` error of the kind
the zstd crate gives, `OutOfMemory` when memory runs out, with the message
`zstd compression failed: ` and zstd's reason. An error from decompressing an entry
is an `InvalidFormat` error naming it, `zstd decompression failed for <entry>: ` and
the reason, because the stored bytes are damaged, except when its kind is
`OutOfMemory`: the file may be good, so that one is an `Io` error of that kind with
the same message. The one-call decompression reports no error of its own: when it
fails, for lack of memory or for any other reason, the stream path decodes the entry
again and gives the error if it fails too.

**Example — write two hashed columns, then read one back:**

```rust
use sfmtool_archive_io::{read_binary_array, write_binary_entry_hashed, format_hash};
use xxhash_rust::xxh3::Xxh3;
use zip::{ZipArchive, ZipWriter};

let positions: Vec<f64> = vec![0.0, 1.0, 2.0, 3.0];
let indexes: Vec<u32> = vec![0, 1];

let mut zip = ZipWriter::new(std::io::Cursor::new(Vec::new()));
let mut section = Xxh3::new();
write_binary_entry_hashed(&mut zip, "points/indexes.2.uint32.zst",
                          bytemuck::cast_slice(&indexes), 3, &mut section)?;
write_binary_entry_hashed(&mut zip, "points/positions_xy.2.2.float64.zst",
                          bytemuck::cast_slice(&positions), 3, &mut section)?;
let section_digest = section.digest128();          // → content_hash.json.zst
let hex = format_hash(section_digest);

let buf = zip.finish()?.into_inner();
let mut archive = ZipArchive::new(std::io::Cursor::new(buf))?;
let read: Vec<f64> = read_binary_array(&mut archive, "points/positions_xy.2.2.float64.zst", 4)?;
```

Note the entry names: the crate treats them as opaque strings, so the
`{field}.{dims…}.{dtype}.zst` convention is enforced by each format crate
building its own names (`sfmtool-sfmr-format`'s and `sfmtool-matches-format`'s
`entries` modules do this from the counts in the metadata), and by the reader
passing the element count it expects. Why those modules are shaped as they
are is the [implementation note](#implementation-notes) "A format crate spells
each entry name once".

## Implementation notes

**Alignment is the hazard the read path is built around.** A `Vec<u8>` returned
by the decompressor promises only 1-byte alignment, while reinterpreting it as
`u32`/`f32`/`f64` needs 4 or 8. `bytemuck::cast_slice` *panics* on a misaligned
buffer, so both read paths — `read_binary_array` (via its private `cast_or_copy`
helper) and the `raw_to_*` family — try the cast first and fall back to copying
through a freshly allocated, correctly aligned `Vec<T>`. The fast path is the
common one, because allocators over-align sizeable allocations; the fallback
exists so that correctness does not depend on the allocator's alignment. Which branch runs is not
observable in the result.

**`read_binary_array` and `raw_to_*` disagree about trailing bytes on purpose.**
`read_binary_array` knows the expected element count and rejects any length
mismatch with a `ShapeMismatch` naming the entry — that is the format's shape
check. `raw_to_*` is used by verifiers that already hold the bytes they hashed
and are re-reading them for structural checks; it silently drops a trailing
partial element rather than panicking, on the grounds that a truncated entry is
about to fail a structural check anyway and the verifier's job is to report, not
to abort.

**The misaligned branch is not reachable through the archive.** Whether a
decompressed buffer lands aligned is the allocator's choice, which is why
`cast_or_copy` is split out of `read_binary_array` at all: the test constructs a
guaranteed-misaligned slice and calls the helper directly, so folding it back
into its caller would leave the fallback untested.

**A batch read reports the first unreadable entry in archive order.** Decoding
runs concurrently, so "the error" would otherwise be whichever worker lost the
race, and a file with two corrupt entries would report differently from run to
run. `read_all` collects one `Result` per entry and reassembles them in the
order the ZIP lists, so the entry a caller is told about is a property of the
file.

**Decompressing in parallel is a scheduling change and nothing else.** A zstd
frame expands to the same bytes wherever it is expanded, so a format crate that
moves its read path onto `DecodedEntries` parses byte-identical arrays; the
shared conversion helpers behind `binary_array` and `uint128_array` are what
keeps the rest identical too.

**JSON bytes have one spelling.** `write_json_entry` stores exactly what
`json_entry_bytes` returns, which is `canonical_json_bytes`: compact, with no
trailing newline, the keys of every map sorted by their UTF-8 bytes (the order
of a `BTreeMap<String, _>`) and the fields of every struct in declaration
order. A caller that needs a JSON entry's digest without writing an archive
(`sfmtool-sfmr-format`'s hash-only write path does) calls `json_entry_bytes`,
so the digest it computes is the one a written file would carry.

The keys are sorted by the writer, not by the map, because the order a map
holds its keys in depends on the build: with `serde_json`'s `preserve_order`
feature, which Cargo turns on for every crate in the build once one crate asks
for it, a `serde_json::Value` object keeps its keys in the order they were
inserted. The workspace's build has it on: `sfm-explorer` asks for it so that
the tool catalog's example arguments and `inputSchema` properties, and the
viewer's replies, keep the order they are written in, and the crates whose
tests check stored JSON ask for it as a dev-dependency, so that those tests
run in that build however they are run. Without the sort, a `json!` object, an object converted with
`serde_json::to_value` from a struct, or one built from a Python dict would be
written in the order the code or the caller happened to build it, and the bytes
and every digest over them would change with that order and with the build's
features. `canonical_json_bytes` wraps the serializer and collects each map's
entries, sorts them and hands them on; a struct reaches a serializer through
`serialize_struct` rather than `serialize_map`, so its fields keep their
order. Those are the bytes `serde_json::to_vec` writes in a build without
`preserve_order` for every value a format stores, since each map such a value
holds is a `Value` object or a `BTreeMap<String, _>`. A struct with a `#[serde(flatten)]` field is
serialized as a map and so is sorted; no stored type has one.

So every JSON a format stores, and any other JSON sfmtool keeps on disk or
hashes (`sfm web-export`'s `scene.json`, a mip level's record), is written
through `write_json_entry`, `json_entry_bytes` or `canonical_json_bytes`,
never with `serde_json::to_vec` or `to_string` directly. JSON written by hand
in an order of its own (the workspace marker, the layout file, a patch file)
does not take its order from a map either. The tests
`stored_json` in `sfmtool-sfmr-format` and `sfmtool-matches-format` check the
stored bytes: every entry of the checked-in `.sfmr` files written again, the
version and the keys an older file lacks edited out as text, and fixed values
whose JSON entries must stay what this writer has always written.

**Neither the hasher nor the compressor is re-exported.** Format crates depend
on `xxhash-rust` themselves, because `write_binary_entry_hashed` takes an `Xxh3`
by reference and the section-level hashing lives in their write paths. A format crate that wants
`zstd` directly (only the round-trip tests do) declares it as a dev-dependency;
the library paths all go through `zstd_compress`.

**The image-name rule is here because three formats store image names.**
`.sfmr`, `.matches` and `.kdf` each hold an `images/names.json.zst` list of
paths relative to the workspace directory, and each refuses, on write and on
read, a name that is not one; the rule is defined in the `.sfmr` format's
[`images/names.json.zst`](sfmr-file-format.md#imagesnamesjsonzst). One function
keeps a name one format accepts from being one another refuses. It returns the
reason as a `String`, as `sfmtool_camrig_format::validate_pattern` does, and
each format crate wraps it in its own `InvalidFormat` error.

**A format crate spells each entry name once.** `sfmtool-sfmr-format` and
`sfmtool-matches-format` each hold an `entries` module with one function per
archive entry, which returns that entry's name.
An entry name carries the entry's shape and element type
(`tracks/keypoints_xy.{observation_count}.2.float32.zst`), so it is not a
label: the reader looks entries up by exact name, the writer creates them and
the verifier rehashes them. If each of the three wrote the name out, the three
copies could disagree, and a disagreement would show only as a failed lookup or
a wrong content hash. With one function per entry the template is written
once; callers pass the dimension counts and the function lays out the name.

A dimension parameter is `impl Display`, not `usize`, because the same count
reaches these functions in different integer types: a `usize` local in the
reader and writer, a `u32` read from section metadata, such as the rig
`sensor_count` the `.sfmr` verifier passes. The count is only
interpolated into the name, so a wider parameter type is simpler than an
`as usize` cast at each call site. The cost is that `Display` also accepts a
float or a signed value, so the signature says less about the intended
argument than a concrete type would.

Because read, write and verify all take their names from one module, a wrong
name there is wrong in all three alike, and every round-trip test still
passes. Two tests in each crate cover this. `entry_names_are_pinned` calls each
function and compares the result with a name spelled out literally in the
test; every other test that names an entry also spells it literally rather
than calling the module, since calling it would make the test agree with
whatever the module produces. That pin covers spelling and shape, but which
count sizes an entry is chosen at the call sites, so passing one count where
another belongs escapes it; `archive_entry_names_pin_call_sites` pins the
entry listing of archives the writer produces to catch that.

## Testing

[archive_file/tests.rs](../../crates/sfmtool-archive-io/src/archive_file/tests.rs)
checks what `in_file` makes of each kind of error, that it changes no error that
names a file already, and that a missing file and one that is not an archive are
named. Each format crate's tests damage a file in several ways and check that
each of its readers names it once.

[sfmtool-archive-io/src/tests.rs](../../crates/sfmtool-archive-io/src/tests.rs)
covers the primitives in isolation: JSON and binary round trips (including the
empty array), the element-count rejections for `read_binary_array` and
`read_uint128_array`, `format_hash`'s zero-padded lowercase output, `parse_hash`
as its inverse together with the strings it rejects (wrong length, uppercase, a
leading `+`, non-hex characters), `parse_hash_bytes`'s byte order, and the three
failure modes a corrupt file produces — a missing entry is a `Zip` error, a
non-zstd payload an `InvalidFormat` error naming the entry, and a well-formed
entry whose payload is not JSON a `Json` error. No input makes zstd run out of
memory in a test, so the functions that turn zstd's error into this crate's are
given one: a failed compression is an `Io` error of the same kind, and a failed
decompression is one only for `OutOfMemory`, while a frame cut short and one with a
damaged block header are `InvalidFormat`. One test pins that
`zstd_compress` really honours its level, on a payload chosen so the level can
show: a repetitive buffer bottoms out at the same size at every level and
incompressible noise comes back byte-identical, so it uses pseudo-random data
over a four-symbol alphabet, where the extra search effort pays.

`DecodedEntries` is tested against the entry-at-a-time readers rather than on
its own terms, over an archive holding one of every kind of entry a format crate
reads — JSON, a `u32` column, an `f32` column compared by bit pattern, a digest
column, an empty one. Every buffer must equal what `read_zst_entry` returns for
the same entry, every typed accessor must equal its free-function counterpart,
and the length-mismatch and missing-entry errors must render the same string.
The archive-order rule gets a file with two unreadable entries, read repeatedly,
which must name the earlier one every time. An entry that is not zstd, which
fails `read_all`, must neither fail `read_where` nor be among its names when the
predicate leaves it out.

The one-call decompression is tested against the stream path it stands in for:
over empty, short, one-block and several-block payloads the two return the same
bytes, and the one-call path is the one taken. A frame that records no size
goes to the stream, and so does an entry with no stored bytes, which is the
stream path's error from every reader. A frame header rewritten to claim 100
bytes more or fewer than it holds, and an entry missing its last bytes, give
exactly the stream path's error whatever size the caller expects. A header
claiming 4 GiB for a few stored bytes, or a caller expecting a size the header
does not record, gets no one-call size. So does a valid frame needing a window
larger than the stream decoder accepts, single-segment or not, whose stream
error every reader gives. Two frames back to back, a skippable frame before or
after the frame, and a skippable frame alone each decode, and `read_zst_entry`,
`read_binary_array` and `DecodedEntries::read_all` each refuse them, naming the
entry, while the same payload as one frame reads. An element count whose
byte size does not fit in a `usize` is a `ShapeMismatch`, not an overflow. A recorded stored size larger
than the central directory's offset reserves no more than that offset.

[sfmtool-archive-io/src/image_name/tests.rs](../../crates/sfmtool-archive-io/src/image_name/tests.rs)
gives the image-name rule names it must accept (spaces, non-ASCII characters, a
deep path, colons after the start, components such as `...` and `x.`) and each
form it must refuse, with a fragment of the reason each refusal must give, and
pins the whole error `validate_image_names` gives for the first refused name of
a list, and the whole error `validate_unique_image_names` gives for the first
repeat, with names that differ only in case or in a file number's padding
accepted as different. The same file gives `file_number_span` each kind of name the file
number rule reads a number from or refuses one for, splits names at their file
number with `image_name_parts`, sorts frames past their
zero padding, names in several directories and names without numbers with
`image_name_order`, and checks that `compare_image_names` is antisymmetric,
equal only for the same name and transitive over a set that mixes numbered
and unnumbered names, `f_5x.jpg` among them.

Two properties get dedicated tests because everything above rests on them:
`write_binary_entry_hashed` must produce the same digest as hashing the two
buffers by hand in write order *and* leave both entries readable in the archive,
and the alignment fallbacks must return the same values as the borrowing path for
a slice deliberately placed at an address congruent to 1 modulo the element
alignment (derived from the real base address, not by prepending a byte and
hoping). `row_major_elements` and `row_major_bytes` must borrow a standard-layout
array and return a column-major one, one with a negative stride and a strided
view as owned copies holding the standard array's values in row-major order.
Whole-file round trips through real data live in each format crate's own
tests, including, for the `.sift`, `.sfmr` and `.matches` writers, a value whose
arrays are all out of standard layout, which must write the same section hashes
as its standard-layout twin.

[read_version/tests.rs](../../crates/sfmtool-archive-io/src/read_version/tests.rs)
checks a version on each side of each edge of the versions read, and versions
beyond `u32`, and two doc tests check that bounds out of order, and an oldest
version of 0, do not compile. Each format crate's tests check the whole refusal
its own readers give, with its own versions in it.

[stored_camera/tests.rs](../../crates/sfmtool-archive-io/src/stored_camera/tests.rs)
checks that only the exact former name is converted, that a panorama is
converted within the tolerance and refused beyond it, and that a list holding a
camera of the older form, or one with a bad parameter, is refused with its index.

[camera_model/tests.rs](../../crates/sfmtool-archive-io/src/camera_model/tests.rs)
checks each rule on a camera's parameters, over every model in the table.

## Non-goals

- **No format schema.** The crate does not know entry names, required entries,
  versions or sections; each format crate supplies those. The one piece of
  metadata it defines is the `workspace` object (`WorkspaceMetadata` and
  `WorkspaceContents`), because `.sfmr` and `.matches` embed the same object and
  keep one definition of it here. `.kdf` defines its own
  `KdfWorkspaceMetadata`. The rule a reader finds that workspace by
  (`resolve_workspace_dir`) is here for the same reason: every format that
  records a workspace resolves it the same way. So is the image-name rule
  (`validate_image_name`): every format that stores image names refuses the
  same ones. So is the comparison of a file's version with the versions a
  reader reads (`check_read_version`), which each format crate calls with its
  own constants.
- **No verification.** Recomputing and comparing digests is each format crate's
  `verify_*` function, since only the format knows its sections and its
  structural constraints.
- **No streaming or partial writes.** Entries are compressed in one shot from a
  buffer the caller already holds, and a file is written whole.
- **No big-endian targets.** The crate fails to compile on a big-endian target
  rather than write byte-swapped columns; supporting one would mean swapping each
  element on read and write, which nothing implements.
