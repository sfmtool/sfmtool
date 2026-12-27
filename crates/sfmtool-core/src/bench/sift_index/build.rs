// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The build of a workspace's SIFT index: read every `.sift` file, build the
//! forest, write it at its key's path and open it.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use rayon::prelude::*;
use sfmtool_archive_io::parse_hash_bytes;
use sfmtool_sift_format::{SiftError, DESCRIPTOR_DIM};

use super::key::{sift_sources, SiftIndexKey};
use crate::camera::mipmap::write_cachedir_tag;
use crate::features::kdforest::{
    FeatureGeometry, FeatureOrigin, KdForestError, KdForestParams, KdForestU8, KdfError,
    KdfOpenOptions, KdfSiftSources, KdfWorkspaceContents, KdfWorkspaceMetadata, KdfWriteOptions,
    LazyKdForestU8, KDF_FORMAT_VERSION,
};
use crate::progress::{Cancelled, Progress};
use crate::progress_note;
use crate::reconstruction::data::SfmrReconstruction;

/// An index [`build_sift_index`] wrote and opened.
pub struct BuiltSiftIndex {
    /// The `.kdf` that was written.
    pub path: PathBuf,
    /// The key it is named by.
    pub key: SiftIndexKey,
    /// The file, open.
    pub forest: LazyKdForestU8,
    /// How many descriptors it holds.
    pub descriptors: usize,
    /// How many images it has a row for, which are those with a `.sift` file.
    pub images: usize,
}

/// Why [`build_sift_index`] wrote no index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BuildSiftIndexError {
    /// No image of the reconstruction has a `.sift` file.
    NoSiftFiles,
    /// The `.sift` files hold no feature.
    NoFeatures,
    /// A `.sift` file cannot be read. When several cannot, this is the first
    /// in the image name order.
    SiftFile {
        /// The file.
        path: PathBuf,
        /// What went wrong.
        problem: String,
    },
    /// The forest cannot be built.
    Forest(KdForestError),
    /// The index, or the directory it goes in, cannot be written, as in a
    /// read-only workspace.
    Write {
        /// The file or the directory.
        path: PathBuf,
        /// What went wrong.
        problem: String,
    },
    /// The index was written and cannot be opened.
    Reopen {
        /// The file.
        path: PathBuf,
        /// What went wrong.
        problem: String,
    },
    /// The caller asked the build to stop. An index that was there before it
    /// is still there, whole.
    Cancelled,
}

impl BuildSiftIndexError {
    fn sift_file(path: &Path, error: SiftError) -> Self {
        match error {
            SiftError::Cancelled(_) => Self::Cancelled,
            error => Self::SiftFile {
                path: path.to_path_buf(),
                problem: error.to_string(),
            },
        }
    }

    fn write(path: &Path, problem: impl fmt::Display) -> Self {
        Self::Write {
            path: path.to_path_buf(),
            problem: problem.to_string(),
        }
    }
}

impl fmt::Display for BuildSiftIndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSiftFiles => write!(
                f,
                "No image of this reconstruction has a .sift file, so there is nothing to index."
            ),
            Self::NoFeatures => write!(
                f,
                "Every .sift file of this reconstruction is empty, so there is nothing to index."
            ),
            Self::SiftFile { path, problem } => {
                write!(f, "Cannot read {}: {problem}", path.display())
            }
            Self::Forest(e) => write!(f, "Cannot build the forest: {e}"),
            Self::Write { path, problem } => {
                write!(f, "Cannot write {}: {problem}", path.display())
            }
            Self::Reopen { path, problem } => write!(
                f,
                "Wrote {} and then could not open it: {problem}",
                path.display()
            ),
            Self::Cancelled => write!(f, "{Cancelled}"),
        }
    }
}

impl std::error::Error for BuildSiftIndexError {}

impl From<Cancelled> for BuildSiftIndexError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

/// Build the SIFT index of the images of `recon` that have a `.sift` file,
/// write it in the workspace at its key's path
/// ([`SiftIndexKey::index_path`]) and open it.
///
/// Its image table has a row for each of those images, in the image name
/// order. It is built and written again where an index with this key is there
/// already. `progress` gets three phases, `read descriptors`, `build forest`
/// and `write index`.
///
/// ```no_run
/// use sfmtool_core::bench::build_sift_index;
/// use sfmtool_core::progress::Progress;
/// use sfmtool_core::SfmrReconstruction;
///
/// # fn run() -> Result<(), Box<dyn std::error::Error>> {
/// let recon = SfmrReconstruction::load("scene.sfmr".as_ref(), &Progress::none())?;
/// let built = build_sift_index(&recon, &Progress::none())?;
/// println!("{} descriptors in {}", built.descriptors, built.path.display());
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// As [`BuildSiftIndexError`] says. A build that fails or is cancelled leaves
/// no partial file, and an index that was there stays as it was: the writer
/// streams into a temporary sibling and renames it over the index at the end.
pub fn build_sift_index(
    recon: &SfmrReconstruction,
    progress: &Progress<'_>,
) -> Result<BuiltSiftIndex, BuildSiftIndexError> {
    build_sift_index_with(recon, KdfOpenOptions::default(), progress)
}

/// [`build_sift_index`], opening what it wrote with `open`.
pub(crate) fn build_sift_index_with(
    recon: &SfmrReconstruction,
    open: KdfOpenOptions,
    progress: &Progress<'_>,
) -> Result<BuiltSiftIndex, BuildSiftIndexError> {
    let sources = sift_sources(recon);
    if sources.is_empty() {
        return Err(BuildSiftIndexError::NoSiftFiles);
    }

    // How the time divides on a 370-image, 3M-descriptor capture: about 0.2 s
    // of reading against 3.4 s of forest and some 2 s of writing, or
    // 0.04 / 0.62 / 0.35. On a 4054-image, 40M-descriptor one the read stays
    // the smallest of the three at 4.4 s against 46 s and 30 s, or
    // 0.05 / 0.57 / 0.37, so the two shapes agree to within a sixteenth and
    // these shares are the sixteenths between them. Exact
    // sixteenths, because the weights are normalised in `f32` and three that
    // sum to one only approximately leave the finished bar a hair short of its
    // end. Each stage reports within its own share -- the read per image, the
    // forest per leaf, the write per batch of blocks -- so the bar moves
    // through all three.
    let [read, forest_share, write] = progress.split([0.0625, 0.5625, 0.375]);
    let Corpus {
        descriptors,
        origins,
        geometry,
        feature_tool_hashes,
        sift_content_hashes,
    } = read_corpus(&sources, &read)?;
    if origins.is_empty() {
        return Err(BuildSiftIndexError::NoFeatures);
    }

    let count = origins.len();
    let forest = {
        let phase = forest_share.phase("build forest");
        KdForestU8::build(
            &descriptors,
            count,
            DESCRIPTOR_DIM,
            KdForestParams::default(),
            &phase,
        )
        .map_err(|e| match e {
            KdForestError::Cancelled => BuildSiftIndexError::Cancelled,
            e => BuildSiftIndexError::Forest(e),
        })?
    };
    // The forest keeps its own copy of the descriptors, so from here the corpus
    // buffer is a second one nothing reads. On a 40M-descriptor capture that is
    // 5.2 GB, and the write that follows is the longest stage of the build.
    drop(descriptors);

    let workspace = workspace_metadata(recon);
    let key = SiftIndexKey::of_images(
        &workspace.contents.feature_prefix_dir,
        sources
            .iter()
            .zip(&sift_content_hashes)
            .map(|((name, _), hash)| (*name, u128::from_be_bytes(*hash)))
            .collect(),
        KDF_FORMAT_VERSION,
    );
    let path = key.index_path(&recon.workspace_dir);
    let images = sources.len();
    let sift = KdfSiftSources {
        workspace,
        image_names: sources.iter().map(|(name, _)| name.to_string()).collect(),
        feature_tool_hashes,
        sift_content_hashes,
        origins,
        geometry,
    };
    {
        let phase = write.phase("write index");
        let directory = path.parent().expect("the index directory");
        // Not `create_dir_all`: the workspace is there, since the `.sift`
        // files were read from it.
        if let Err(e) = std::fs::create_dir(directory) {
            if !directory.is_dir() {
                return Err(BuildSiftIndexError::write(directory, e));
            }
        }
        write_cachedir_tag(directory).map_err(|e| BuildSiftIndexError::write(directory, e))?;
        // Replacing what is there: a rebuild is the person asking for this
        // index rather than for a second one.
        let options = KdfWriteOptions {
            replace_existing: true,
            ..KdfWriteOptions::default()
        };
        forest
            .write_kdf(&path, Some(&sift), &options, &phase)
            .map_err(|e| match e {
                KdfError::Cancelled(_) => BuildSiftIndexError::Cancelled,
                e => BuildSiftIndexError::write(&path, e),
            })?;
    }

    let forest = LazyKdForestU8::open(&path, open).map_err(|e| BuildSiftIndexError::Reopen {
        path: path.clone(),
        problem: e.to_string(),
    })?;
    Ok(BuiltSiftIndex {
        path,
        key,
        forest,
        descriptors: count,
        images,
    })
}

/// The workspace the `.kdf` records: the reconstruction's own, found from the
/// index's directory.
fn workspace_metadata(recon: &SfmrReconstruction) -> KdfWorkspaceMetadata {
    let contents = &recon.metadata.workspace.contents;
    KdfWorkspaceMetadata {
        absolute_path: recon.workspace_dir.to_string_lossy().into_owned(),
        relative_path: "..".into(),
        contents: KdfWorkspaceContents {
            feature_tool: contents.feature_tool.clone(),
            feature_type: contents.feature_type.clone(),
            feature_options: contents.feature_options.clone(),
            feature_prefix_dir: contents.feature_prefix_dir.clone(),
        },
    }
}

/// One capture's `.sift` files, read into the arrays the forest and the file
/// are made of.
struct Corpus {
    /// Every descriptor of every image end to end, [`DESCRIPTOR_DIM`] bytes to
    /// the row, in image order and within an image in feature order.
    descriptors: Vec<u8>,
    /// Which image and which of its features each corpus row came from.
    origins: Vec<FeatureOrigin>,
    /// Each corpus row's keypoint centre and affine shape.
    geometry: Vec<FeatureGeometry>,
    /// Per image, zero for a `.sift` file that records no readable one.
    feature_tool_hashes: Vec<[u8; 16]>,
    /// Per image.
    sift_content_hashes: Vec<[u8; 16]>,
}

/// The two identities one `.sift` file records, as the image table holds them.
struct Identities {
    feature_tool: [u8; 16],
    content: [u8; 16],
}

/// Where one image's features go, handed to whichever worker reads that image.
///
/// The two slices are that image's own stretch of the corpus, disjoint from
/// every other slot's, so the files are read in whatever order the workers take
/// them and every row still lands where image order puts it.
struct Slot<'a> {
    path: &'a Path,
    /// `features * DESCRIPTOR_DIM` bytes.
    descriptors: &'a mut [u8],
    /// `features` rows, which is what says how many the file is expected to
    /// hold.
    geometry: &'a mut [FeatureGeometry],
}

/// What one image's read came back with: the value, `None` for a file the read
/// skipped because the caller asked it to stop, and `Err` with what went wrong.
type Outcome<T, E> = Result<Option<T>, E>;

/// Read every `.sift` file of the capture into one corpus, in image order.
///
/// The files are read in parallel -- each is an open, a seek and a zstd expand,
/// with nothing shared between two of them -- and the order they come back in
/// is not the order they are placed. **Two passes are what keeps that from
/// costing a second copy of the corpus.** The first reads each file's metadata,
/// which is a few hundred bytes and says how many features the file holds; the
/// counts give every image its offset, so the second pass expands straight into
/// its own stretch of one buffer sized exactly once. Collecting whole images
/// and concatenating them afterwards would hold the capture twice over, and on
/// a 40M-descriptor capture one copy is 5.2 GB.
///
/// The two passes are the phases `count features` and `read features`, each
/// reporting a count per image through a counter its workers share. A cancel is
/// read before each file, so a stopping build finishes at most one file per
/// worker and hands back nothing. When several files fail, the one named is the
/// first in image order, whichever worker reached it first.
fn read_corpus(
    sources: &[(&str, PathBuf)],
    progress: &Progress<'_>,
) -> Result<Corpus, BuildSiftIndexError> {
    let mut phase = progress.phase("read descriptors");
    // Counting is a twelfth of the read on a warm cache and rather more on a
    // cold one, where it is the pass that pays for finding 4054 files at all:
    // 0.38 s against 3.97 s warm, 1.53 s against 4.11 s cold.
    let [counting, reading] = phase.split([0.125, 0.875]);
    let counts = feature_counts(sources, &counting)?;
    let corpus = read_features(sources, &counts, &reading)?;
    progress_note!(phase, "{} descriptors", corpus.origins.len());
    Ok(corpus)
}

/// How many features each source holds, off its metadata alone.
fn feature_counts(
    sources: &[(&str, PathBuf)],
    progress: &Progress<'_>,
) -> Result<Vec<usize>, BuildSiftIndexError> {
    let phase = progress.phase("count features");
    let tally = Tally::new(&phase, sources.len());
    let counted: Vec<Outcome<usize, BuildSiftIndexError>> = sources
        .par_iter()
        .map(|(_, path)| {
            if phase.is_cancelled() {
                return Ok(None);
            }
            let count = match sfmtool_sift_format::read_sift_metadata(path) {
                Ok((_, metadata, _)) => metadata.feature_count as usize,
                Err(e) => return Err(BuildSiftIndexError::sift_file(path, e)),
            };
            tally.one();
            Ok(Some(count))
        })
        .collect();
    settle(counted, &phase)
}

/// Expand every file's features into one corpus, `counts` having said where
/// each image's rows go.
fn read_features(
    sources: &[(&str, PathBuf)],
    counts: &[usize],
    progress: &Progress<'_>,
) -> Result<Corpus, BuildSiftIndexError> {
    let phase = progress.phase("read features");
    let rows: usize = counts.iter().sum();
    let mut descriptors = vec![0u8; rows * DESCRIPTOR_DIM];
    let mut geometry = vec![[[0.0f32; 2]; 3]; rows];
    // Which image and which feature a row is depends on the counts alone, so
    // the column is filled here rather than by the workers.
    let mut origins = Vec::with_capacity(rows);
    for (image, count) in (0u32..).zip(counts) {
        origins.extend((0..*count as u32).map(|feature| FeatureOrigin {
            image_index: image,
            image_feature_index: feature,
        }));
    }

    let tally = Tally::new(&phase, sources.len());
    let mut descriptor_rest = descriptors.as_mut_slice();
    let mut geometry_rest = geometry.as_mut_slice();
    let mut slots = Vec::with_capacity(sources.len());
    for ((_, path), count) in sources.iter().zip(counts) {
        let (mine, rest) = descriptor_rest.split_at_mut(count * DESCRIPTOR_DIM);
        descriptor_rest = rest;
        let (shapes, rest) = geometry_rest.split_at_mut(*count);
        geometry_rest = rest;
        slots.push(Slot {
            path,
            descriptors: mine,
            geometry: shapes,
        });
    }

    let read: Vec<Outcome<Identities, BuildSiftIndexError>> = slots
        .into_par_iter()
        .map(|slot| {
            if phase.is_cancelled() {
                return Ok(None);
            }
            // Each read gets the build's cancellation but not its reports,
            // which the tally of files covers.
            let data = match sfmtool_sift_format::read_sift_features(slot.path, &phase.silenced()) {
                Ok(data) => data,
                Err(sfmtool_sift_format::SiftError::Cancelled(_)) => return Ok(None),
                Err(e) => return Err(BuildSiftIndexError::sift_file(slot.path, e)),
            };
            // The file is opened twice, so a file rewritten between the two
            // reads is the one thing the offsets cannot absorb. It is caught
            // here rather than trusted, because the alternative is descriptors
            // landing in another image's rows.
            if data.positions_xy.len() != slot.geometry.len() {
                return Err(BuildSiftIndexError::SiftFile {
                    path: slot.path.to_path_buf(),
                    problem: format!(
                        "it holds {} features and held {} a moment ago, so it was written while \
                         this index was being built. Build it again.",
                        data.positions_xy.len(),
                        slot.geometry.len()
                    ),
                });
            }
            slot.descriptors.copy_from_slice(&data.descriptors);
            for ((row, centre), shape) in slot
                .geometry
                .iter_mut()
                .zip(&data.positions_xy)
                .zip(&data.affine_shapes)
            {
                *row = [*centre, shape[0], shape[1]];
            }
            // The identities the file records, read off the very archive the
            // descriptors came out of: the index's key is made of these, so it
            // names the features the index holds whatever is written meanwhile.
            let content = parse_hash_bytes(&data.content_hash.content_xxh128).map_err(|e| {
                BuildSiftIndexError::SiftFile {
                    path: slot.path.to_path_buf(),
                    problem: format!("content hash {e}"),
                }
            })?;
            tally.one();
            Ok(Some(Identities {
                feature_tool: parse_hash_bytes(&data.content_hash.feature_tool_xxh128)
                    .unwrap_or_default(),
                content,
            }))
        })
        .collect();
    let identities = settle(read, &phase)?;

    Ok(Corpus {
        descriptors,
        origins,
        geometry,
        feature_tool_hashes: identities.iter().map(|id| id.feature_tool).collect(),
        sift_content_hashes: identities.iter().map(|id| id.content).collect(),
    })
}

/// What a pass over the files came to, as the call's own answer.
///
/// A cancel outranks a failure: a call that was asked to stop hands back
/// nothing whatever else it ran into. Otherwise the failure reported is the first in
/// **image** order rather than the first a worker hit, so two unreadable files
/// name the same one on every run.
pub(in crate::bench) fn settle<T, E: From<Cancelled>>(
    outcomes: Vec<Outcome<T, E>>,
    progress: &Progress<'_>,
) -> Result<Vec<T>, E> {
    progress.check_cancel()?;
    let mut values = Vec::with_capacity(outcomes.len());
    for outcome in outcomes {
        values.push(outcome?.ok_or(Cancelled)?);
    }
    Ok(values)
}

/// The counter the workers of one pass report through.
///
/// They finish in whatever order the files come back in, so what moves the bar
/// is how many are done rather than which one a worker is on -- the same shape
/// the forest build's own counter has. The count is taken and reported under
/// one lock, so the counts arrive in increasing order.
pub(in crate::bench) struct Tally<'p, 'a> {
    progress: &'p Progress<'a>,
    done: Mutex<u64>,
    total: u64,
}

impl<'p, 'a> Tally<'p, 'a> {
    pub(in crate::bench) fn new(progress: &'p Progress<'a>, total: usize) -> Self {
        Self {
            progress,
            done: Mutex::new(0),
            total: total as u64,
        }
    }

    /// Count one file, and say so.
    pub(in crate::bench) fn one(&self) {
        let mut done = self.done.lock().unwrap_or_else(PoisonError::into_inner);
        *done += 1;
        self.progress.count(*done, Some(self.total), "image");
    }
}
