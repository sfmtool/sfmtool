// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use sfmtool_progress::Progress;

use crate::read::{read_metadata_only, stored_scalar_type, StoredScalar};
use crate::{DecodedNode, KdfError, KdfFile, KdfOpenOptions, KdfScalar, Verification};

/// Verify the `.kdf` at `path`, whatever its scalar type, as every sfmtool
/// format crate's verifier does.
///
/// Returns `(true, [])` for a file that passes, and `(false, [reason])` for
/// one that breaks a rule of the format or whose bytes do not match the
/// digests it records: an `InvalidFormat`, `ShapeMismatch` or `Integrity`
/// failure, which includes a version this build no longer reads. The checks
/// are those of [`verify_kdf_counts`] under [`KdfOpenOptions::default`], which
/// stop at the first failure, so the list holds at most one reason. `progress`
/// receives what [`verify_kdf_counts`] reports, and a cancel is an error,
/// [`KdfError::Cancelled`], rather than a verdict.
///
/// ```no_run
/// use sfmtool_progress::Progress;
///
/// let (valid, errors) =
///     sfmtool_kdf_format::verify_kdf("corpus.kdf".as_ref(), &Progress::none())?;
/// if !valid {
///     eprintln!("corpus.kdf is damaged: {}", errors.join("; "));
/// }
/// # Ok::<(), sfmtool_kdf_format::KdfError>(())
/// ```
///
/// # Errors
///
/// [`KdfError`] when the file cannot be checked at all: it cannot be read or
/// holds a zstd frame that does not decode, whether a single-frame entry or
/// one block of a corpus (`IoPath`), is not a ZIP archive or holds JSON that
/// does not parse (`Zip`, `Json`), or needs more memory than the default limits
/// allow (`ResourceLimit`), the last three in the `InFile` that names the file;
/// `Cancelled` when `progress` is cancelled.
pub fn verify_kdf(path: &Path, progress: &Progress<'_>) -> Result<(bool, Vec<String>), KdfError> {
    let checked = read_metadata_only(path)
        .and_then(|metadata| stored_scalar_type(&metadata).map_err(|e| e.in_file(path)))
        .and_then(|scalar| match scalar {
            StoredScalar::U8 => verify_kdf_counts::<u8>(path, KdfOpenOptions::default(), progress),
            StoredScalar::F32 => {
                verify_kdf_counts::<f32>(path, KdfOpenOptions::default(), progress)
            }
        });
    match checked {
        Ok(_) => Ok((true, Vec::new())),
        // The verdict is on the file the caller named, so the reason is given
        // without the name, as the other formats' verifiers give theirs.
        Err(KdfError::InFile { source, .. })
            if matches!(
                *source,
                KdfError::InvalidFormat(_) | KdfError::ShapeMismatch(_) | KdfError::Integrity(_)
            ) =>
        {
            Ok((false, vec![source.to_string()]))
        }
        Err(e) => Err(e),
    }
}

/// Read and verify every tree, descriptor, and origin block of a `.kdf` whose
/// scalar type is `S`, and count what was read.
///
/// This is where a `.kdf`'s integrity is established. Two things are checked and
/// they are independent: that the bytes on disk are the bytes the file records
/// digests for, which [`KdfFile::verify_content`] settles section by section,
/// and that what those bytes decode to is a well-formed forest — every node
/// reachable once, every feature ID a permutation, and every descriptor on the
/// right side of the splits above it.
/// The first failure is returned as an error; [`verify_kdf`] reports it the way
/// every format's verifier does.
///
/// Ordinary reading checks neither, so a file that has never been through here
/// is a file whose blocks have only ever been checked for shape.
///
/// Each check has half of `progress`, an even split rather than a measured one:
/// the digests report the count of blocks read, as `block`, and the forest's
/// structure the count of trees walked, as `tree`. A cancel stops either
/// before its next block or leaf, with [`KdfError::Cancelled`].
pub fn verify_kdf_counts<S: KdfScalar>(
    path: &Path,
    options: KdfOpenOptions,
    progress: &Progress<'_>,
) -> Result<Verification, KdfError> {
    let [digests, structure] = progress.split([1.0, 1.0]);
    let file = KdfFile::<S>::open(path, options)?;
    file.verify_content(&digests)?;
    check_forest(&file, &structure).map_err(|e| e.in_file(path))
}

/// Check that what the blocks of `file` decode to is a well-formed forest, the
/// second half of [`verify_kdf_counts`], and count what was read.
fn check_forest<S: KdfScalar>(
    file: &KdfFile<S>,
    structure: &Progress<'_>,
) -> Result<Verification, KdfError> {
    let mut chunk_addresses = HashSet::new();
    let trees = file.tree_count() as u64;
    structure.count(0, Some(trees), "tree");
    for ti in 0..file.tree_count() {
        let mut seen_nodes = HashSet::new();
        let mut seen_features = vec![false; file.len()];
        // The splits above the node being read, one per level. A node waiting
        // on the stack holds only its depth and the split its parent adds, so
        // the memory is linear in the depth of a tree that need not be
        // balanced.
        let mut constraints: Vec<Constraint<S>> = Vec::new();
        let mut stack = Vec::new();
        if let Some(root) = file.root(ti) {
            stack.push((root, 0, None));
        }
        while let Some((address, parent_depth, constraint)) = stack.pop() {
            constraints.truncate(parent_depth);
            constraints.extend(constraint);
            if !seen_nodes.insert(address.logical) {
                return Err(KdfError::InvalidFormat(format!(
                    "tree {ti} revisits logical node {}",
                    address.logical
                )));
            }
            chunk_addresses.insert((ti, address.chunk));
            match file.node(ti as u32, address)? {
                DecodedNode::Internal {
                    split_dimension,
                    split,
                    left,
                    right,
                } => {
                    for (child, left) in [(right, false), (left, true)] {
                        let constraint = Constraint {
                            dim: split_dimension as usize,
                            split,
                            left,
                        };
                        stack.push((child, constraints.len(), Some(constraint)));
                    }
                }
                DecodedNode::Leaf { .. } => {
                    structure.check_cancel()?;
                    let leaf = file.leaf(ti as u32, address)?;
                    for &id in &leaf.feature_ids {
                        let Some(mark) = seen_features.get_mut(id as usize) else {
                            return Err(KdfError::InvalidFormat(
                                "leaf feature ID out of range".into(),
                            ));
                        };
                        if std::mem::replace(mark, true) {
                            return Err(KdfError::InvalidFormat(format!(
                                "tree {ti} repeats feature ID {id}"
                            )));
                        }
                        let row = file.vector(id)?;
                        for c in &constraints {
                            let ord = row[c.dim].total_cmp(c.split);
                            if (c.left && ord == std::cmp::Ordering::Greater)
                                || (!c.left && ord == std::cmp::Ordering::Less)
                            {
                                return Err(KdfError::InvalidFormat(format!(
                                    "tree {ti} violates a split constraint"
                                )));
                            }
                        }
                    }
                }
            }
        }
        let declared_nodes: usize = file.metadata().trees[ti]
            .chunks
            .iter()
            .map(|c| c.node_count as usize)
            .sum();
        if seen_nodes.len() != declared_nodes || seen_features.iter().any(|v| !v) {
            return Err(KdfError::InvalidFormat(format!(
                "tree {ti} is incomplete or has unreachable nodes"
            )));
        }
        structure.count(ti as u64 + 1, Some(trees), "tree");
    }
    let origin_blocks = file
        .metadata()
        .origin_block_rows
        .map_or(0, |q| file.len().div_ceil(q as usize));
    if origin_blocks > 0 {
        let ids: Vec<u32> = (0..file.len() as u32).collect();
        let origins = file.resolve_origins(&ids)?.expect("SIFT mode");
        let image_count = file.image_count().expect("SIFT mode");
        let mut seen = HashSet::new();
        for origin in origins {
            if origin.image_index as usize >= image_count || !seen.insert(origin) {
                return Err(KdfError::InvalidFormat(
                    "invalid or duplicate feature origin".into(),
                ));
            }
        }
    }
    let descriptor_blocks = file
        .len()
        .div_ceil(file.metadata().descriptor_block_rows as usize);
    let geometry_blocks = if file.has_feature_geometry() {
        for block in 0..descriptor_blocks {
            structure.check_cancel()?;
            file.feature_geometry_block(block as u32)?;
        }
        descriptor_blocks
    } else {
        0
    };
    // Descriptors not reached by malformed incomplete trees are still
    // forced above because every valid tree must cover every feature.
    Ok(Verification {
        trees: file.tree_count(),
        chunks: chunk_addresses.len(),
        descriptor_blocks,
        geometry_blocks,
        origin_blocks,
        features: file.len(),
    })
}

/// The side of one split that every vector below it must be on.
struct Constraint<S> {
    dim: usize,
    split: S,
    left: bool,
}

/// Verify all referenced SIFT identities, bounds, and descriptor bytes.
///
/// Reads the whole `.sift` file of every image the index draws features from,
/// so it runs as long as the capture is large. `progress` receives the count
/// of images checked, as `image`, and each `.sift` read runs under it
/// silenced, so a cancel stops the read in progress as well as the loop, with
/// [`KdfError::Cancelled`].
pub fn verify_sift_sources(
    path: &Path,
    options: KdfOpenOptions,
    progress: &Progress,
) -> Result<Verification, KdfError> {
    let file = KdfFile::<u8>::open(path, options)?;
    // A check that fails here is about the `.kdf`, so its error names it; one
    // of reading a `.sift` file names that file instead.
    let in_kdf = |e: KdfError| e.in_file(path);
    let Some(table) = file.image_table() else {
        return Err(in_kdf(KdfError::InvalidFormat(
            "forest has no SIFT sources".into(),
        )));
    };
    let workspace =
        resolve_workspace(path, file.metadata().workspace.as_ref().expect("validated"))?;
    let ids: Vec<u32> = (0..file.len() as u32).collect();
    let origins = file.resolve_origins(&ids)?.expect("SIFT mode");
    let mut by_image: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    for (id, origin) in origins.iter().enumerate() {
        by_image
            .entry(origin.image_index)
            .or_default()
            .push((id as u32, origin.image_feature_index));
    }
    let prefix = &file
        .metadata()
        .workspace
        .as_ref()
        .expect("validated")
        .contents
        .feature_prefix_dir;
    let total = by_image.len() as u64;
    progress.count(0, Some(total), "image");
    let reading = progress.silenced();
    for (done, (image_index, members)) in by_image.into_iter().enumerate() {
        progress.check_cancel()?;
        let image_name = Path::new(&table.names[image_index as usize]);
        let parent = image_name.parent().unwrap_or_else(|| Path::new(""));
        let base = image_name
            .file_name()
            .ok_or_else(|| in_kdf(KdfError::InvalidFormat("image name has no basename".into())))?;
        let mut sift_name = base.to_os_string();
        sift_name.push(".sift");
        let sift_path = workspace.join(parent).join(prefix).join(sift_name);
        if !sift_path.is_file() {
            return Err(KdfError::MissingSource(sift_path));
        }
        let (_, metadata, hashes) = sfmtool_sift_format::read_sift_metadata(&sift_path)?;
        let sift_hash = |hex: &str| {
            sfmtool_archive_io::parse_hash_bytes(hex).map_err(|e| {
                KdfError::InvalidFormat(format!("SIFT source {}: hash is {e}", sift_path.display()))
            })
        };
        let tool = sift_hash(&hashes.feature_tool_xxh128)?;
        let content = sift_hash(&hashes.content_xxh128)?;
        if tool != table.feature_tool_hashes[image_index as usize]
            || content != table.sift_content_hashes[image_index as usize]
        {
            return Err(in_kdf(KdfError::Integrity(format!(
                "SIFT identity mismatch for {}",
                sift_path.display()
            ))));
        }
        let sift = sfmtool_sift_format::read_sift(&sift_path, &reading)?;
        for (id, image_feature) in members {
            if image_feature >= metadata.feature_count {
                return Err(in_kdf(KdfError::InvalidFormat(
                    "origin image_feature_index out of range".into(),
                )));
            }
            let stored = file.vector_for_verify(id)?;
            if stored
                != sift
                    .descriptors
                    .row(image_feature as usize)
                    .as_slice()
                    .expect("contiguous")
            {
                return Err(in_kdf(KdfError::Integrity(format!(
                    "source descriptor differs for feature {id}"
                ))));
            }
            let position = sift.positions_xy.row(image_feature as usize);
            let feature = image_feature as usize;
            let expected = [
                [position[0], position[1]],
                [
                    sift.affine_shapes[[feature, 0, 0]],
                    sift.affine_shapes[[feature, 0, 1]],
                ],
                [
                    sift.affine_shapes[[feature, 1, 0]],
                    sift.affine_shapes[[feature, 1, 1]],
                ],
            ];
            let actual = file.feature_geometry(id)?.expect("SIFT geometry");
            if actual
                .iter()
                .flatten()
                .zip(expected.iter().flatten())
                .any(|(stored, source)| stored.to_bits() != source.to_bits())
            {
                return Err(in_kdf(KdfError::Integrity(format!(
                    "source feature geometry differs for feature {id}"
                ))));
            }
        }
        progress.count(done as u64 + 1, Some(total), "image");
    }
    Ok(Verification {
        trees: file.tree_count(),
        chunks: 0,
        descriptor_blocks: file
            .len()
            .div_ceil(file.metadata().descriptor_block_rows as usize),
        geometry_blocks: file
            .len()
            .div_ceil(file.metadata().descriptor_block_rows as usize),
        origin_blocks: file
            .metadata()
            .origin_block_rows
            .map_or(0, |q| file.len().div_ceil(q as usize)),
        features: file.len(),
    })
}

/// The workspace `kdf` records, found by the rule `.sfmr` uses
/// ([`sfmtool_archive_io::resolve_workspace_dir`]): a recorded directory counts
/// only when it holds `.sfm-workspace.json`. `MissingSource` names the
/// `.kdf`'s directory when no lookup finds one.
fn resolve_workspace(
    kdf: &Path,
    workspace: &crate::KdfWorkspaceMetadata,
) -> Result<PathBuf, KdfError> {
    sfmtool_archive_io::resolve_workspace_dir(
        kdf,
        &workspace.relative_path,
        &workspace.absolute_path,
    )
    .ok_or_else(|| {
        KdfError::MissingSource(kdf.parent().unwrap_or_else(|| Path::new(".")).to_path_buf())
    })
}

impl From<sfmtool_sift_format::SiftError> for KdfError {
    fn from(value: sfmtool_sift_format::SiftError) -> Self {
        match value {
            sfmtool_sift_format::SiftError::Cancelled(cancelled) => KdfError::Cancelled(cancelled),
            other => KdfError::InvalidFormat(format!("SIFT source: {other}")),
        }
    }
}

impl KdfFile<u8> {
    fn vector_for_verify(&self, id: u32) -> Result<Vec<u8>, KdfError> {
        self.vector(id)
    }
}

#[cfg(test)]
mod tests;
