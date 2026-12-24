// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The structural checks of a `.matches` file, written once for the writer,
//! the reader and the verifier.
//!
//! The content checks work on plain slices and push every finding onto a
//! list, so [`crate::verify_matches`] reports them all from the raw bytes it
//! reads, while [`crate::write_matches`] and [`crate::read_matches`] run
//! [`content_errors`] over a [`MatchesData`] and stop at the first. The rules
//! are those of `specs/formats/matches-file-format.md` § "Data Ordering and
//! Constraints".
//!
//! Each content check expects every slice to be the length its declared count
//! calls for, which each caller establishes first: the writer through
//! [`validate_dimensions`], the reader by reading each entry at the length its
//! name states, and the verifier through its byte-length checks. The checks
//! still index only through `get` or within lengths they have checked
//! themselves, so a slice of the wrong length yields wrong findings, never a
//! panic. Within one family of checks (the pair order, the CSR offsets, the
//! references) each check stops at its first finding.
//!
//! [`validate_structure`] and [`validate_dimensions`] check what only an
//! in-memory [`MatchesData`] can get wrong, the sections and flags supplied
//! and the array shapes, and so serve the writer alone; the reader and the
//! verifier check the same things against the archive's entries.

use crate::entries;
use crate::types::*;
use sfmtool_archive_io::row_major_elements;

/// Return violations of the backbone-specific metadata count rule.
///
/// The required-count error precedes the forbidden-count error so callers
/// that accumulate diagnostics report the same stable order as the writer.
pub(crate) fn check_backbone_counts(metadata: &MatchesMetadata) -> Vec<String> {
    let mut errors = Vec::new();
    if metadata.has_clusters {
        if metadata.cluster_count.is_none() || metadata.cluster_member_count.is_none() {
            errors.push(
                "cluster-bearing file requires metadata.cluster_count and metadata.cluster_member_count"
                    .into(),
            );
        }
        if metadata.image_pair_count.is_some() || metadata.match_count.is_some() {
            errors.push(
                "cluster-bearing file must not set metadata.image_pair_count / match_count".into(),
            );
        }
    } else {
        if metadata.image_pair_count.is_none() || metadata.match_count.is_none() {
            errors.push(
                "pairwise file requires metadata.image_pair_count and metadata.match_count".into(),
            );
        }
        if metadata.cluster_count.is_some() || metadata.cluster_member_count.is_some() {
            errors.push(
                "pairwise file must not set metadata.cluster_count / cluster_member_count".into(),
            );
        }
    }
    errors
}

/// One message for each entry in `names` that the file's metadata says it
/// does not hold, in the order of `names`: an `image_pairs/` entry in a file
/// that stores clusters, a `clusters/` entry in one that stores image pairs,
/// and a `cluster_patches/` or `two_view_geometries/` entry in one whose flag
/// for that section is false. No section hash covers such an entry, so the
/// reader refuses the file with the first and the verifier reports them all.
///
/// An entry counts by its stem ([`entries::stem`]), whatever counts and dtype
/// its name carries. An unknown entry, one whose stem the format version does
/// not define, is read as absent and is not reported. The per-cell columns of
/// a present `cluster_patches/` section are tied to its legend instead, which
/// `cells::cell_entry_errors` checks.
fn stray_entry_errors<'n>(
    metadata: &MatchesMetadata,
    names: impl IntoIterator<Item = &'n str>,
) -> Vec<String> {
    let absent_because = |name: &str| -> Option<&'static str> {
        let section = &name[..name.find('/')? + 1];
        match section {
            "image_pairs/" if metadata.has_clusters => {
                Some("the file stores clusters (metadata.json sets has_clusters)")
            }
            "clusters/" if !metadata.has_clusters => {
                Some("the file stores image pairs (metadata.json does not set has_clusters)")
            }
            "cluster_patches/" if !metadata.has_cluster_patches => {
                Some("metadata.json does not set has_cluster_patches")
            }
            "two_view_geometries/" if !metadata.has_two_view_geometries => {
                Some("metadata.json does not set has_two_view_geometries")
            }
            _ => None,
        }
    };
    names
        .into_iter()
        .filter(|name| entries::is_defined(name))
        .filter_map(|name| {
            absent_because(name).map(|because| format!("{name} is present, and {because}"))
        })
        .collect()
}

/// One message for each entry in `names` that the file's metadata rules out,
/// in the order of `names`: first the entries of a section the file does not
/// hold ([`stray_entry_errors`]), then each entry of a section it does hold
/// whose stem the format defines but whose name is not the one the metadata
/// gives, such as a second entry of a stem beside the expected one, or one
/// under another count or dtype. No section hash covers either, so the reader
/// refuses the file with the first message and the verifier reports them all.
///
/// Only the names are compared, so the messages do not depend on what any
/// entry holds and a caller checks them before decompressing any entry but
/// the metadata. `inlier_count` is `two_view_geometries/metadata.json`'s,
/// where that section is present and states it; without it the inlier
/// column's name is not checked here. The per-cell columns of
/// `cluster_patches/` are tied to its legend and checked by
/// `cells::cell_entry_errors`.
pub(crate) fn entry_name_errors<'n>(
    metadata: &MatchesMetadata,
    inlier_count: Option<u64>,
    names: impl IntoIterator<Item = &'n str> + Clone,
) -> Vec<String> {
    let mut errors = stray_entry_errors(metadata, names.clone());
    let expected = expected_entry_names(metadata, inlier_count);
    errors.extend(
        sfmtool_archive_io::misnamed_entries(&expected, names)
            .into_iter()
            .map(|(name, expected)| misnamed_entry_message(name, expected)),
    );
    errors
}

/// The message for an entry whose stem the format defines but whose name is
/// not `expected`, the one the metadata gives.
pub(crate) fn misnamed_entry_message(name: &str, expected: &str) -> String {
    format!(
        "{name} is present, and the metadata gives {expected} as the one entry of its stem \
         (a file holds each entry the format defines at most once, under the name its \
         metadata gives)"
    )
}

/// The name the metadata gives each entry of the sections the file holds,
/// leaving out the per-cell columns and any whose count the metadata does not
/// state.
fn expected_entry_names(metadata: &MatchesMetadata, inlier_count: Option<u64>) -> Vec<String> {
    let n = metadata.image_count;
    let mut expected: Vec<String> = vec![
        entries::metadata().into(),
        entries::content_hash().into(),
        entries::images_metadata().into(),
        entries::images_names().into(),
        entries::images_feature_counts(n),
        entries::images_image_dims(n),
        entries::images_feature_tool_hashes(n),
        entries::images_sift_content_hashes(n),
    ];
    if metadata.has_clusters {
        expected.push(entries::clusters_metadata().into());
        if let Some(c) = metadata.cluster_count {
            expected.push(entries::clusters_cluster_starts(u64::from(c) + 1));
        }
        if let Some(m) = metadata.cluster_member_count {
            expected.extend([
                entries::clusters_member_images(m),
                entries::clusters_member_features(m),
                entries::clusters_member_positions(m),
                entries::clusters_member_affine_shapes(m),
            ]);
        }
        if metadata.has_cluster_patches {
            expected.push(entries::cluster_patches_metadata().into());
            if let Some(c) = metadata.cluster_count {
                expected.push(entries::cluster_patches_reference_members(c));
            }
            if let Some(m) = metadata.cluster_member_count {
                expected.extend([
                    entries::cluster_patches_member_status(m),
                    entries::cluster_patches_member_zncc(m),
                    entries::cluster_patches_member_shift_px(m),
                    entries::cluster_patches_member_consistency_residual(m),
                ]);
            }
        }
    } else {
        expected.push(entries::image_pairs_metadata().into());
        if let Some(p) = metadata.image_pair_count {
            expected.extend([
                entries::image_pairs_image_index_pairs(p),
                entries::image_pairs_match_counts(p),
            ]);
        }
        if let Some(m) = metadata.match_count {
            expected.extend([
                entries::image_pairs_match_feature_indexes(m),
                entries::image_pairs_match_descriptor_distances(m),
            ]);
        }
        if metadata.has_two_view_geometries {
            expected.extend([
                entries::two_view_geometries_metadata().into(),
                entries::two_view_geometries_config_types().into(),
            ]);
            if let Some(p) = metadata.image_pair_count {
                expected.extend([
                    entries::two_view_geometries_config_indexes(p),
                    entries::two_view_geometries_e_matrices(p),
                    entries::two_view_geometries_f_matrices(p),
                    entries::two_view_geometries_h_matrices(p),
                    entries::two_view_geometries_quaternions_wxyz(p),
                    entries::two_view_geometries_translations_xyz(p),
                    entries::two_view_geometries_inlier_counts(p),
                ]);
            }
            if let Some(i) = inlier_count {
                expected.push(entries::two_view_geometries_inlier_feature_indexes(i));
            }
        }
    }
    expected
}

/// Check that a section's `metadata.json` (`entry`) holds each of `counts`,
/// a key and the value the top-level metadata gives it.
pub(crate) fn section_count_errors(
    entry: &str,
    section_meta: &serde_json::Value,
    counts: &[(&str, u64)],
    errors: &mut Vec<String>,
) {
    for &(key, expected) in counts {
        if section_meta.get(key).and_then(|v| v.as_u64()) != Some(expected) {
            errors.push(format!("{entry} {key} doesn't match top-level metadata"));
        }
    }
}

/// Check that `images/names.json.zst` holds one name per image.
pub(crate) fn image_name_count_errors(
    name_count: usize,
    image_count: usize,
    errors: &mut Vec<String>,
) {
    if name_count != image_count {
        errors.push(format!(
            "image names count {name_count} != image_count {image_count}"
        ));
    }
}

/// Check that every entry of `two_view_geometries/config_types.json.zst` is
/// one of the [`TwoViewGeometryConfig`] names, reporting the first that is
/// not.
pub(crate) fn config_type_errors(config_types: &[String], errors: &mut Vec<String>) {
    if let Some((k, name)) = config_types
        .iter()
        .enumerate()
        .find(|(_, name)| name.parse::<TwoViewGeometryConfig>().is_err())
    {
        errors.push(format!(
            "config_types[{k}] = {name:?} is not a two-view geometry config type"
        ));
    }
}

/// Check that every entry of `images/names.json.zst` is an image name, a path
/// relative to the workspace directory
/// ([`sfmtool_archive_io::validate_image_name`]), and that none repeats
/// another ([`sfmtool_archive_io::validate_unique_image_names`]), reporting
/// the first entry that breaks each rule.
pub(crate) fn image_name_errors(image_names: &[String], errors: &mut Vec<String>) {
    if let Err(error) = sfmtool_archive_io::validate_image_names(image_names) {
        errors.push(error);
    }
    if let Err(error) = sfmtool_archive_io::validate_unique_image_names(image_names) {
        errors.push(error);
    }
}

/// Check that no `image_dims` value is zero. `image_dims` is the `(N, 2)`
/// width/height table, row-major.
pub(crate) fn image_dims_errors(image_dims: &[u32], errors: &mut Vec<String>) {
    if let Some(k) = image_dims.iter().position(|&v| v == 0) {
        errors.push(format!(
            "image_dims[{}] has a zero {} (every dimension must be >= 1)",
            k / 2,
            if k % 2 == 0 { "width" } else { "height" }
        ));
    }
}

/// Check the pairwise backbone's pair table: the pairs sorted with
/// `idx_i < idx_j` and within `image_count`, the per-pair `match_counts` at
/// least 1 and summing to the match count, and every matched feature index
/// within its image's `feature_counts` entry.
///
/// `image_index_pairs` is `(P, 2)` and `match_feature_indexes` `(M, 2)`,
/// row-major. The feature-bounds walk runs only when the counts sum to `M`,
/// since they are the run lengths it advances through.
pub(crate) fn pair_errors(
    image_index_pairs: &[u32],
    match_counts: &[u32],
    match_feature_indexes: &[u32],
    feature_counts: &[u32],
    image_count: usize,
    errors: &mut Vec<String>,
) {
    let pairs = image_index_pairs.as_chunks::<2>().0;
    let matches = match_feature_indexes.as_chunks::<2>().0;

    for (k, &[idx_i, idx_j]) in pairs.iter().enumerate() {
        if idx_i >= idx_j {
            errors.push(format!(
                "image_index_pairs[{k}] = ({idx_i}, {idx_j}): idx_i must be < idx_j"
            ));
            break;
        }
        if idx_i as usize >= image_count || idx_j as usize >= image_count {
            errors.push(format!(
                "image_index_pairs[{k}] = ({idx_i}, {idx_j}): index out of bounds (image_count = {image_count})"
            ));
            break;
        }
        if k > 0 {
            let [prev_i, prev_j] = pairs[k - 1];
            if (idx_i, idx_j) <= (prev_i, prev_j) {
                errors.push(format!(
                    "image_index_pairs not sorted at index {k}: ({prev_i}, {prev_j}) >= ({idx_i}, {idx_j})"
                ));
                break;
            }
        }
    }

    let match_count = matches.len();
    let sum: u64 = match_counts.iter().map(|&c| u64::from(c)).sum();
    let sum_ok = sum == match_count as u64;
    if !sum_ok {
        errors.push(format!(
            "sum of match_counts ({sum}) != match_count ({match_count})"
        ));
    }
    if match_counts.contains(&0) {
        errors.push(
            "match_counts contains values < 1 (pairs with zero matches should not be stored)"
                .into(),
        );
    }
    if !sum_ok {
        return;
    }

    let mut offset = 0usize;
    'pairs: for (&[idx_i, idx_j], &count) in pairs.iter().zip(match_counts) {
        let (Some(&fc_i), Some(&fc_j)) = (
            feature_counts.get(idx_i as usize),
            feature_counts.get(idx_j as usize),
        ) else {
            // An image index out of range, reported by the order check above.
            break;
        };
        let end = offset + count as usize;
        for (m, &[fi, fj]) in matches[offset..end].iter().enumerate() {
            let m = offset + m;
            if fi >= fc_i {
                errors.push(format!(
                    "match_feature_indexes[{m}][0] = {fi} >= feature_counts[{idx_i}] = {fc_i}"
                ));
                break 'pairs;
            }
            if fj >= fc_j {
                errors.push(format!(
                    "match_feature_indexes[{m}][1] = {fj} >= feature_counts[{idx_j}] = {fc_j}"
                ));
                break 'pairs;
            }
        }
        offset = end;
    }
}

/// Check the two-view geometries' inliers against the pair table they
/// verify: the per-pair `inlier_counts` summing to the inlier count, and every
/// inlier one of its pair's candidate matches.
///
/// `inlier_feature_indexes` is `(I, 2)`, row-major, and `candidates` the pair
/// table's `match_counts` and `(M, 2)` `match_feature_indexes`, or `None` when
/// the caller could not read it, which skips the subset walk. The walk also
/// runs only when both count arrays sum to their totals and have one entry per
/// pair; a match-count sum that does not is [`pair_errors`]'s finding.
pub(crate) fn inlier_errors(
    inlier_counts: &[u32],
    inlier_feature_indexes: &[u32],
    candidates: Option<(&[u32], &[u32])>,
    errors: &mut Vec<String>,
) {
    let inliers = inlier_feature_indexes.as_chunks::<2>().0;

    let inlier_count = inliers.len();
    let inlier_sum: u64 = inlier_counts.iter().map(|&c| u64::from(c)).sum();
    if inlier_sum != inlier_count as u64 {
        errors.push(format!(
            "sum of inlier_counts ({inlier_sum}) != inlier_count ({inlier_count})"
        ));
        return;
    }
    let Some((match_counts, match_feature_indexes)) = candidates else {
        return;
    };
    let matches = match_feature_indexes.as_chunks::<2>().0;
    let match_sum: u64 = match_counts.iter().map(|&c| u64::from(c)).sum();
    if match_sum != matches.len() as u64 || inlier_counts.len() != match_counts.len() {
        return;
    }

    // One pair's candidates, sorted for a binary search per inlier, reused
    // across pairs.
    let mut candidates: Vec<[u32; 2]> = Vec::new();
    let mut match_offset = 0usize;
    let mut inlier_offset = 0usize;
    for (k, (&mc, &ic)) in match_counts.iter().zip(inlier_counts).enumerate() {
        let match_end = match_offset + mc as usize;
        let inlier_end = inlier_offset + ic as usize;
        let pair_matches = &matches[match_offset..match_end];
        let pair_inliers = &inliers[inlier_offset..inlier_end];
        match_offset = match_end;
        inlier_offset = inlier_end;
        // Inliers usually keep the order of the candidates they were filtered
        // from, so one merge-walk settles most pairs in linear time; inliers
        // in any other order fall through to the search, which also names the
        // first one that is not a candidate.
        let mut walk = pair_matches.iter();
        if pair_inliers.iter().all(|inlier| walk.any(|m| m == inlier)) {
            continue;
        }
        candidates.clear();
        candidates.extend_from_slice(pair_matches);
        candidates.sort_unstable();
        for (i, pair) in pair_inliers.iter().enumerate() {
            if candidates.binary_search(pair).is_err() {
                let [fi, fj] = *pair;
                errors.push(format!(
                    "inlier ({fi}, {fj}) at index {} for pair {k} is not in candidate matches",
                    inlier_end - pair_inliers.len() + i
                ));
                return;
            }
        }
    }
}

/// Check that every `config_indexes` entry names one of the
/// `config_type_count` entries of `config_types`.
pub(crate) fn config_index_errors(
    config_indexes: &[u8],
    config_type_count: usize,
    errors: &mut Vec<String>,
) {
    if let Some((k, &idx)) = config_indexes
        .iter()
        .enumerate()
        .find(|&(_, &idx)| idx as usize >= config_type_count)
    {
        errors.push(format!(
            "config_indexes[{k}] = {idx} >= config_types length {config_type_count}"
        ));
    }
}

/// The cluster backbone's arrays, as the content checks read them.
pub(crate) struct ClusterSlices<'a> {
    /// `(C + 1,)` CSR offsets into the member arrays.
    pub(crate) cluster_starts: &'a [u32],
    /// `(K,)` each member's image index.
    pub(crate) member_images: &'a [u32],
    /// `(K,)` each member's feature index in its image.
    pub(crate) member_features: &'a [u32],
    /// `(K, 2)` row-major, or `None` to check nothing.
    pub(crate) member_positions: Option<&'a [f32]>,
    /// `(K, 2, 2)` row-major, or `None` to check nothing.
    pub(crate) member_affine_shapes: Option<&'a [f32]>,
}

/// The first way `cluster_starts` fails to be a CSR offset array over
/// `member_count` members, or `None` when it is one: it starts at 0, never
/// decreases, and ends at the member count. Each cluster must also hold at
/// least `min_cluster_members` members, which a file requires to be 2 and an
/// in-memory value read by the orderings of `member_order.rs` leaves at 0.
///
/// An empty `cluster_starts` describes no clusters, and passes only with no
/// members. That a file holds `cluster_count + 1` offsets, so at least one,
/// is a rule about the array's length, which the reader, the verifier,
/// [`validate_dimensions`] and [`validate_cluster_arrays`] each check before
/// the offsets are read.
pub(crate) fn cluster_starts_error(
    cluster_starts: &[u32],
    member_count: usize,
    min_cluster_members: u32,
) -> Option<String> {
    let Some((&first, _)) = cluster_starts.split_first() else {
        return (member_count != 0)
            .then(|| format!("cluster_starts is empty but the file has {member_count} members"));
    };
    if first != 0 {
        return Some(format!("cluster_starts[0] = {first} != 0"));
    }
    for (c, run) in cluster_starts.windows(2).enumerate() {
        let (start, end) = (run[0], run[1]);
        if end < start {
            return Some(format!(
                "cluster_starts not non-decreasing at cluster {c}: {start} > {end}"
            ));
        }
        if end - start < min_cluster_members {
            return Some(format!(
                "cluster {c} has {} members; every cluster must have >= {min_cluster_members}",
                end - start
            ));
        }
    }
    let last = cluster_starts[cluster_starts.len() - 1];
    (last as usize != member_count)
        .then(|| format!("cluster_starts final value {last} != member count {member_count}"))
}

/// Check the cluster backbone: `cluster_starts` a CSR offset array over the
/// members (leading 0, non-decreasing, every cluster of at least 2 members,
/// ending at the member count), then each member's image within
/// `image_count` and feature within that image's `feature_counts` entry, and
/// no `NaN` in the members' geometry.
///
/// Returns whether the offsets can index the members, which is what the
/// member checks here and [`cluster_patch_errors`] need; they are skipped when
/// it is false.
pub(crate) fn cluster_errors(
    backbone: &ClusterSlices<'_>,
    feature_counts: &[u32],
    image_count: usize,
    errors: &mut Vec<String>,
) -> bool {
    let ClusterSlices {
        cluster_starts,
        member_images,
        member_features,
        member_positions,
        member_affine_shapes,
    } = *backbone;
    let member_count = member_images.len();
    if let Some(error) = cluster_starts_error(cluster_starts, member_count, 2) {
        errors.push(error);
        return false;
    }

    for (k, (&img, &feat)) in member_images.iter().zip(member_features).enumerate() {
        let fc = match feature_counts.get(img as usize) {
            Some(&fc) if (img as usize) < image_count => fc,
            _ => {
                errors.push(format!(
                    "member_images[{k}] = {img} >= image_count {image_count}"
                ));
                break;
            }
        };
        if feat >= fc {
            errors.push(format!(
                "member_features[{k}] = {feat} >= feature_counts[{img}] = {fc}"
            ));
            break;
        }
    }

    for (name, values, per_member) in [
        ("member_positions", member_positions, 2),
        ("member_affine_shapes", member_affine_shapes, 4),
    ] {
        if let Some(i) = values.and_then(|v| v.iter().position(|v| v.is_nan())) {
            errors.push(format!("{name}[{}] contains NaN", i / per_member));
        }
    }
    true
}

/// Check `cluster_patches/` against the cluster backbone it enriches: every
/// `member_status` a [`ClusterMemberStatus`] discriminant, each refinable
/// cluster's reference member inside the cluster, marked `reference` and with
/// a non-singular affine shape, and at most one `reference`-or-`kept` member
/// per (cluster, image).
///
/// `member_status` is in the canonical numbering, and `backbone` must have
/// passed [`cluster_errors`]. Without `member_affine_shapes` the singularity
/// check is skipped. The reference and coverage checks stop at the first
/// cluster that breaks one.
pub(crate) fn cluster_patch_errors(
    backbone: &ClusterSlices<'_>,
    reference_members: &[u32],
    member_status: &[u8],
    errors: &mut Vec<String>,
) {
    let ClusterSlices {
        cluster_starts,
        member_images,
        member_affine_shapes,
        ..
    } = *backbone;
    if let Some((k, &status)) = member_status
        .iter()
        .enumerate()
        .find(|(_, &s)| ClusterMemberStatus::from_u8(s).is_none())
    {
        errors.push(format!(
            "member_status[{k}] = {status} is not a valid ClusterMemberStatus discriminant"
        ));
    }

    let reference_code = ClusterMemberStatus::Reference as u8;
    let kept_code = ClusterMemberStatus::Kept as u8;
    let mut covering: Vec<(u32, usize)> = Vec::new();
    for (c, (run, &reference)) in cluster_starts.windows(2).zip(reference_members).enumerate() {
        let (start, end) = (run[0], run[1]);
        if reference != CLUSTER_REFERENCE_UNREFINABLE {
            if reference < start || reference >= end {
                errors.push(format!(
                    "reference_members[{c}] = {reference} outside cluster member range [{start}, {end})"
                ));
                break;
            }
            let k = reference as usize;
            let status = member_status.get(k).copied();
            if status != Some(reference_code) {
                errors.push(format!(
                    "reference_members[{c}] = {reference} has status {}, expected {reference_code} (reference)",
                    status.map_or_else(|| "missing".to_string(), |s| s.to_string())
                ));
                break;
            }
            // A cluster's reference member carries `S_ref`, its own detector
            // affine shape, in the backbone's shape array. The value is not
            // checkable without the `.sift` data, but it must be invertible:
            // every consumer that wants a reference-relative warp recovers it
            // as `W = S·S_ref⁻¹` through that member's shape.
            if let Some(s) = member_affine_shapes.and_then(|s| s.get(k * 4..k * 4 + 4)) {
                let det = f64::from(s[0]) * f64::from(s[3]) - f64::from(s[1]) * f64::from(s[2]);
                if !det.is_finite() || det == 0.0 {
                    errors.push(format!(
                        "member_affine_shapes[{k}] (cluster {c}'s reference member) is singular \
                         (det {det})"
                    ));
                    break;
                }
            }
        }

        // At most one Reference/Kept member per (cluster, image). The
        // cluster's covering members are sorted by (image, member), so a
        // second member on an image follows the first; the one reported is
        // the earliest such second member, the first a scan in member order
        // would meet.
        covering.clear();
        for m in start as usize..end as usize {
            let (Some(&status), Some(&img)) = (member_status.get(m), member_images.get(m)) else {
                break;
            };
            if status == reference_code || status == kept_code {
                covering.push((img, m));
            }
        }
        covering.sort_unstable();
        if let Some(pair) = covering
            .windows(2)
            .filter(|pair| pair[0].0 == pair[1].0)
            .min_by_key(|pair| pair[1].1)
        {
            let ((img, prev), (_, m)) = (pair[0], pair[1]);
            errors.push(format!(
                "cluster {c}: members {prev} and {m} are both reference/kept for image {img}"
            ));
            break;
        }
    }
}

/// The findings of every content check above on `data`, in the order the
/// checks run: image names, image dimensions, then the pair table and the two-view
/// geometries over it, or the cluster backbone, its patches and their per-cell
/// columns ([`MemberCellData`](crate::MemberCellData)'s own check).
///
/// For a `data` whose arrays have the shapes its counts declare, as the writer
/// checks with [`validate_dimensions`] and the reader guarantees by reading
/// each entry at its stated length.
pub(crate) fn content_errors(data: &MatchesData) -> Vec<String> {
    let mut errors = Vec::new();
    let image_count = data.metadata.image_count as usize;
    let feature_counts = row_major_elements(&data.feature_counts);

    image_name_errors(&data.image_names, &mut errors);
    image_dims_errors(&row_major_elements(&data.image_dims), &mut errors);

    if let Some(pairs) = &data.image_pairs {
        let match_counts = row_major_elements(&pairs.match_counts);
        let match_feature_indexes = row_major_elements(&pairs.match_feature_indexes);
        pair_errors(
            &row_major_elements(&pairs.image_index_pairs),
            &match_counts,
            &match_feature_indexes,
            &feature_counts,
            image_count,
            &mut errors,
        );
        if let Some(tvg) = &data.two_view_geometries {
            inlier_errors(
                &row_major_elements(&tvg.inlier_counts),
                &row_major_elements(&tvg.inlier_feature_indexes),
                Some((&match_counts, &match_feature_indexes)),
                &mut errors,
            );
            config_index_errors(
                &row_major_elements(&tvg.config_indexes),
                tvg.config_types.len(),
                &mut errors,
            );
        }
    }

    if let Some(clusters) = &data.clusters {
        cluster_section_errors(data, clusters, image_count, true, &mut errors);
    }

    errors
}

/// The findings of the cluster checks on `clusters`, the backbone of `data`:
/// [`cluster_errors`], then, with `check_patches`, [`cluster_patch_errors`]
/// and the per-cell columns' own check on `data.cluster_patches`.
fn cluster_section_errors(
    data: &MatchesData,
    clusters: &ClustersData,
    image_count: usize,
    check_patches: bool,
    errors: &mut Vec<String>,
) {
    let feature_counts = row_major_elements(&data.feature_counts);
    let cluster_starts = row_major_elements(&clusters.cluster_starts);
    let member_images = row_major_elements(&clusters.member_images);
    let member_features = row_major_elements(&clusters.member_features);
    let member_positions = clusters.member_positions.as_ref().map(row_major_elements);
    let member_affine_shapes = clusters
        .member_affine_shapes
        .as_ref()
        .map(row_major_elements);
    let backbone = ClusterSlices {
        cluster_starts: &cluster_starts,
        member_images: &member_images,
        member_features: &member_features,
        member_positions: member_positions.as_deref(),
        member_affine_shapes: member_affine_shapes.as_deref(),
    };
    let consistent = cluster_errors(&backbone, &feature_counts, image_count, errors);
    if let (true, true, Some(cp)) = (consistent, check_patches, &data.cluster_patches) {
        let member_status = row_major_elements(&cp.member_status);
        cluster_patch_errors(
            &backbone,
            &row_major_elements(&cp.reference_members),
            &member_status,
            errors,
        );
        if let Some(error) = cp
            .member_cells
            .as_ref()
            .and_then(|cells| cells.validation_error(&member_status))
        {
            errors.push(error);
        }
    }
}

/// Check that the arrays of a cluster-backbone `data` agree with one another,
/// so that code may index one by the values of another: the image arrays all
/// sized by `image_names`, `cluster_starts` a CSR offset array over
/// `member_images`, every member-parallel and cluster-parallel array of
/// `clusters` and `cluster_patches` sized by those two, and the rest of what
/// [`cluster_errors`] checks (every member's image and feature in range
/// among them).
///
/// This is for a value that neither the reader nor the writer has checked: a
/// [`MatchesData`] has public fields, so a caller can build one whose arrays
/// disagree. The counts come from the arrays, not from `data.metadata`, and
/// the members' geometry may be absent. The checks and their messages are the
/// writer's ([`validate_dimensions`], [`cluster_errors`]), so a value the
/// reader returned passes.
pub(crate) fn validate_cluster_arrays(
    data: &MatchesData,
    clusters: &ClustersData,
) -> Result<(), MatchesError> {
    let image_count = data.image_names.len();
    validate_image_dimensions(data, image_count)?;
    validate_cluster_dimensions(
        data,
        clusters.cluster_starts.len().saturating_sub(1),
        clusters.member_images.len(),
        false,
    )?;
    let mut errors = Vec::new();
    cluster_section_errors(data, clusters, image_count, false, &mut errors);
    match errors.into_iter().next() {
        Some(error) => Err(MatchesError::InvalidFormat(error)),
        None => Ok(()),
    }
}

/// Validate the backbone rule, section dependencies, and metadata flag /
/// summary-count consistency of the data handed to the writer.
pub(crate) fn validate_structure(data: &MatchesData) -> Result<(), MatchesError> {
    macro_rules! invalid {
        ($cond:expr, $msg:expr) => {
            if $cond {
                return Err(MatchesError::InvalidFormat($msg.into()));
            }
        };
    }

    let has_pairs = data.image_pairs.is_some();
    let has_clusters = data.clusters.is_some();

    invalid!(
        has_pairs && has_clusters,
        "exactly one of image_pairs / clusters must be present (both supplied)"
    );
    invalid!(
        !has_pairs && !has_clusters,
        "exactly one of image_pairs / clusters must be present (neither supplied)"
    );
    invalid!(
        data.cluster_patches.is_some() && !has_clusters,
        "cluster_patches requires the clusters section"
    );
    invalid!(
        data.two_view_geometries.is_some() && !has_pairs,
        "two_view_geometries requires the image_pairs section"
    );

    // Metadata flags must agree with the supplied sections.
    invalid!(
        data.metadata.has_clusters != has_clusters,
        format!(
            "metadata.has_clusters ({}) doesn't match clusters presence ({has_clusters})",
            data.metadata.has_clusters
        )
    );
    invalid!(
        data.metadata.has_cluster_patches != data.cluster_patches.is_some(),
        format!(
            "metadata.has_cluster_patches ({}) doesn't match cluster_patches presence ({})",
            data.metadata.has_cluster_patches,
            data.cluster_patches.is_some()
        )
    );
    invalid!(
        data.metadata.has_two_view_geometries != data.two_view_geometries.is_some(),
        format!(
            "metadata.has_two_view_geometries ({}) doesn't match two_view_geometries presence ({})",
            data.metadata.has_two_view_geometries,
            data.two_view_geometries.is_some()
        )
    );

    // Backbone-specific summary counts: pairwise files carry
    // image_pair_count / match_count, cluster files carry cluster_count /
    // cluster_member_count — never both.
    if let Some(error) = check_backbone_counts(&data.metadata).into_iter().next() {
        return Err(MatchesError::InvalidFormat(error));
    }

    Ok(())
}

/// Return a [`MatchesError::ShapeMismatch`] of `$msg` unless `$cond` holds.
macro_rules! check {
    ($cond:expr, $msg:expr) => {
        if !($cond) {
            return Err(MatchesError::ShapeMismatch($msg.into()));
        }
    };
}

/// Check that every array the writer is handed has the shape the metadata's
/// counts declare, and that the arrays the format requires are present.
pub(crate) fn validate_dimensions(
    data: &MatchesData,
    image_count: usize,
) -> Result<(), MatchesError> {
    validate_image_dimensions(data, image_count)?;

    // Image pairs
    if let Some(pairs) = &data.image_pairs {
        let pair_count = data.metadata.image_pair_count.unwrap_or(0) as usize;
        let match_count = data.metadata.match_count.unwrap_or(0) as usize;

        check!(
            pairs.image_index_pairs.shape() == [pair_count, 2],
            format!(
                "image_index_pairs shape {:?} != [{pair_count}, 2]",
                pairs.image_index_pairs.shape()
            )
        );
        check!(
            pairs.match_counts.len() == pair_count,
            format!(
                "match_counts len {} != pair_count {pair_count}",
                pairs.match_counts.len()
            )
        );
        check!(
            pairs.match_feature_indexes.shape() == [match_count, 2],
            format!(
                "match_feature_indexes shape {:?} != [{match_count}, 2]",
                pairs.match_feature_indexes.shape()
            )
        );
        check!(
            pairs.match_descriptor_distances.len() == match_count,
            format!(
                "match_descriptor_distances len {} != match_count {match_count}",
                pairs.match_descriptor_distances.len()
            )
        );
    }

    validate_cluster_dimensions(
        data,
        data.metadata.cluster_count.unwrap_or(0) as usize,
        data.metadata.cluster_member_count.unwrap_or(0) as usize,
        true,
    )?;

    // TVG dimensions
    if let Some(tvg) = &data.two_view_geometries {
        let pair_count = data.metadata.image_pair_count.unwrap_or(0) as usize;
        let inlier_count = tvg.metadata.inlier_count as usize;

        check!(
            tvg.metadata.image_pair_count as usize == pair_count,
            format!(
                "TVG image_pair_count {} != pair_count {pair_count}",
                tvg.metadata.image_pair_count
            )
        );
        check!(
            tvg.config_indexes.len() == pair_count,
            format!(
                "config_indexes len {} != pair_count {pair_count}",
                tvg.config_indexes.len()
            )
        );
        check!(
            tvg.inlier_counts.len() == pair_count,
            format!(
                "inlier_counts len {} != pair_count {pair_count}",
                tvg.inlier_counts.len()
            )
        );
        check!(
            tvg.inlier_feature_indexes.shape() == [inlier_count, 2],
            format!(
                "inlier_feature_indexes shape {:?} != [{inlier_count}, 2]",
                tvg.inlier_feature_indexes.shape()
            )
        );
        check!(
            tvg.f_matrices.shape() == [pair_count, 3, 3],
            format!(
                "f_matrices shape {:?} != [{pair_count}, 3, 3]",
                tvg.f_matrices.shape()
            )
        );
        check!(
            tvg.e_matrices.shape() == [pair_count, 3, 3],
            format!(
                "e_matrices shape {:?} != [{pair_count}, 3, 3]",
                tvg.e_matrices.shape()
            )
        );
        check!(
            tvg.h_matrices.shape() == [pair_count, 3, 3],
            format!(
                "h_matrices shape {:?} != [{pair_count}, 3, 3]",
                tvg.h_matrices.shape()
            )
        );
        check!(
            tvg.quaternions_wxyz.shape() == [pair_count, 4],
            format!(
                "quaternions_wxyz shape {:?} != [{pair_count}, 4]",
                tvg.quaternions_wxyz.shape()
            )
        );
        check!(
            tvg.translations_xyz.shape() == [pair_count, 3],
            format!(
                "translations_xyz shape {:?} != [{pair_count}, 3]",
                tvg.translations_xyz.shape()
            )
        );
    }

    Ok(())
}

/// Check that each image array of `data` holds `image_count` images.
fn validate_image_dimensions(data: &MatchesData, image_count: usize) -> Result<(), MatchesError> {
    check!(
        data.image_names.len() == image_count,
        format!(
            "image_names count {} != image_count {image_count}",
            data.image_names.len()
        )
    );
    check!(
        data.feature_tool_hashes.len() == image_count,
        format!(
            "feature_tool_hashes len {} != image_count {image_count}",
            data.feature_tool_hashes.len()
        )
    );
    check!(
        data.sift_content_hashes.len() == image_count,
        format!(
            "sift_content_hashes len {} != image_count {image_count}",
            data.sift_content_hashes.len()
        )
    );
    check!(
        data.feature_counts.len() == image_count,
        format!(
            "feature_counts len {} != image_count {image_count}",
            data.feature_counts.len()
        )
    );
    check!(
        data.image_dims.shape() == [image_count, 2],
        format!(
            "image_dims shape {:?} != [{image_count}, 2]",
            data.image_dims.shape()
        )
    );

    Ok(())
}

/// Check that the arrays of `data.clusters` and `data.cluster_patches` hold
/// `cluster_count` clusters and `member_count` members. The members' geometry
/// must be present when `require_member_geometry`, as it must in a file.
fn validate_cluster_dimensions(
    data: &MatchesData,
    cluster_count: usize,
    member_count: usize,
    require_member_geometry: bool,
) -> Result<(), MatchesError> {
    // Clusters
    if let Some(clusters) = &data.clusters {
        check!(
            clusters.cluster_starts.len() == cluster_count + 1,
            format!(
                "cluster_starts len {} != cluster_count + 1 ({})",
                clusters.cluster_starts.len(),
                cluster_count + 1
            )
        );
        check!(
            clusters.member_images.len() == member_count,
            format!(
                "member_images len {} != cluster_member_count {member_count}",
                clusters.member_images.len()
            )
        );
        check!(
            clusters.member_features.len() == member_count,
            format!(
                "member_features len {} != cluster_member_count {member_count}",
                clusters.member_features.len()
            )
        );
        // The members' geometry, required in a cluster file. A value without
        // it cannot gain it here: the detections live in the `.sift` rows
        // `member_features` names, which this crate never opens.
        let (member_positions, member_affine_shapes) =
            (&clusters.member_positions, &clusters.member_affine_shapes);
        if require_member_geometry && (member_positions.is_none() || member_affine_shapes.is_none())
        {
            return Err(MatchesError::ShapeMismatch(
                "clusters.member_positions and clusters.member_affine_shapes are required: \
                 supply the members' detected keypoint positions (M, 2) and affine shapes \
                 (M, 2, 2), copied from the referenced `.sift` files, or re-run \
                 `sfm match --cluster` to regenerate the file"
                    .into(),
            ));
        }
        if let Some(member_positions) = member_positions {
            check!(
                member_positions.shape() == [member_count, 2],
                format!(
                    "member_positions shape {:?} != [{member_count}, 2]",
                    member_positions.shape()
                )
            );
        }
        if let Some(member_affine_shapes) = member_affine_shapes {
            check!(
                member_affine_shapes.shape() == [member_count, 2, 2],
                format!(
                    "member_affine_shapes shape {:?} != [{member_count}, 2, 2]",
                    member_affine_shapes.shape()
                )
            );
        }
    }

    // Cluster patches
    if let Some(cp) = &data.cluster_patches {
        check!(
            cp.reference_members.len() == cluster_count,
            format!(
                "reference_members len {} != cluster_count {cluster_count}",
                cp.reference_members.len()
            )
        );
        check!(
            cp.member_status.len() == member_count,
            format!(
                "member_status len {} != cluster_member_count {member_count}",
                cp.member_status.len()
            )
        );
        check!(
            cp.member_zncc.len() == member_count,
            format!(
                "member_zncc len {} != cluster_member_count {member_count}",
                cp.member_zncc.len()
            )
        );
        check!(
            cp.member_consistency_residual.len() == member_count,
            format!(
                "member_consistency_residual len {} != cluster_member_count {member_count}",
                cp.member_consistency_residual.len()
            )
        );
        check!(
            cp.member_shift_px.len() == member_count,
            format!(
                "member_shift_px len {} != cluster_member_count {member_count}",
                cp.member_shift_px.len()
            )
        );
        if let Some(cells) = &cp.member_cells {
            for (name, shape, expected) in [
                (
                    "member_cell_shift_px",
                    cells.shift_px.shape(),
                    &[member_count, 3, 3, 2][..],
                ),
                (
                    "member_cell_zncc",
                    cells.zncc.shape(),
                    &[member_count, 3, 3],
                ),
                (
                    "member_cell_status",
                    cells.status.shape(),
                    &[member_count, 3, 3],
                ),
                (
                    "member_cell_iterations",
                    cells.iterations.shape(),
                    &[member_count],
                ),
            ] {
                check!(
                    shape == expected,
                    format!("{name} shape {shape:?} != {expected:?} (cluster_member_count {member_count})")
                );
            }
        }
    }

    Ok(())
}
