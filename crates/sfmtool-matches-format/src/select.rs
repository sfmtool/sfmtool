// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Cluster selection: derive a self-shaped `.matches` subset from a
//! cluster-backbone file.
//!
//! [`MatchesData::select_clusters`] applies a per-member / per-cluster
//! predicate ([`ClusterSelect`]) and produces a new, writable [`MatchesData`]
//! holding only the surviving clusters and members, with images, member
//! indexes, and cluster numbering densely renumbered. The derivation is
//! recorded in the output metadata (`matching_options["cluster_selection"]`).
//! The operation is specified in `specs/core/features/cluster-selection.md`,
//! and the derived file's contract in `specs/formats/matches-file-format.md`
//! § "Cluster Selection (Derived Files)".

use ndarray::{Array1, Array2, Array3};

use crate::types::*;
use crate::validate::validate_cluster_arrays;
use sfmtool_archive_io::row_major_elements;

/// Selection predicate for [`MatchesData::select_clusters`].
///
/// A predicate, not a strategy: it decides which members and clusters
/// survive, and never reorders anything — clusters keep their file order
/// (densely renumbered) and members keep their within-cluster order.
#[derive(Debug, Clone)]
pub struct ClusterSelect {
    /// Minimum number of distinct selected images among a cluster's kept
    /// members for the cluster to survive. Must be ≥ 2 (a written cluster
    /// needs ≥ 2 members).
    pub min_span: u32,
    /// Optional image restriction, by image name (entries of
    /// `images/names.json.zst`). When set, members on any other image are
    /// dropped before the span test, and the output image table becomes
    /// exactly this set (in file order) — including requested images that
    /// end up with zero members. Every requested name must exist in the
    /// source file.
    pub restrict_images: Option<Vec<String>>,
    /// Optional cluster restriction, by **source** cluster id. When set, a
    /// cluster survives only when its source id is requested; the axis
    /// composes with `restrict_images` (each applies its own) and leaves the
    /// image table untouched on its own. Every requested id must be a valid
    /// cluster index of the source.
    pub restrict_cluster_ids: Option<Vec<u32>>,
    /// Member statuses that survive selection when the source carries a
    /// `cluster_patches/` section. Ignored (every member is a candidate)
    /// when the source has no `cluster_patches/`.
    pub accepted_statuses: Vec<ClusterMemberStatus>,
}

impl Default for ClusterSelect {
    fn default() -> Self {
        Self {
            min_span: 2,
            restrict_images: None,
            restrict_cluster_ids: None,
            accepted_statuses: vec![ClusterMemberStatus::Reference, ClusterMemberStatus::Kept],
        }
    }
}

impl ClusterSelect {
    /// The selection options as the JSON provenance object recorded in the
    /// derived file's `matching_options["cluster_selection"]` (together with
    /// the source file's content hash, added by `select_clusters`).
    ///
    /// `source_selection` is the source's own `cluster_selection` record when
    /// the source was itself a selection. An unwritten derivation has no
    /// `content_xxh128`, so nesting the source's record is what keeps the
    /// chain naming the archive it started from; the key is omitted entirely
    /// when the source is an ordinary file.
    ///
    /// `restrict_cluster_ids` is likewise recorded only when a cluster-id
    /// restriction was requested, as the sorted, deduplicated source ids.
    fn provenance(
        &self,
        source_content_xxh128: &str,
        source_selection: Option<serde_json::Value>,
    ) -> serde_json::Value {
        let mut record = serde_json::json!({
            "source_content_xxh128": source_content_xxh128,
            "min_span": self.min_span,
            "restrict_images": self.restrict_images,
            "accepted_statuses": self
                .accepted_statuses
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>(),
        });
        if let Some(ids) = &self.restrict_cluster_ids {
            let mut sorted = ids.clone();
            sorted.sort_unstable();
            sorted.dedup();
            record
                .as_object_mut()
                .expect("json! built an object")
                .insert("restrict_cluster_ids".into(), serde_json::json!(sorted));
        }
        if let Some(prior) = source_selection {
            record
                .as_object_mut()
                .expect("json! built an object")
                .insert("source_selection".into(), prior);
        }
        record
    }
}

impl MatchesData {
    /// Derive a new cluster-backbone [`MatchesData`] holding only the
    /// clusters and members that pass `opts` — a self-shaped, writable
    /// subset.
    ///
    /// Clusters the source could not refine, and clusters outside a
    /// `restrict_cluster_ids` restriction, are dropped; a member is kept
    /// when its status is accepted and its image is selected; a cluster is
    /// kept when its kept members span at least `min_span` images. Survivors
    /// are densely renumbered in source order, every member-parallel array is
    /// gathered by the same mask, and an image restriction makes the image
    /// table exactly the requested set. A kept cluster whose reference member
    /// was dropped gets [`CLUSTER_REFERENCE_UNREFINABLE`]. The derivation is
    /// recorded in `matching_options["cluster_selection"]`, and the output's
    /// `content_hash` is empty until [`crate::write_matches`] computes it.
    ///
    /// Errors when the source stores the pairwise backbone, when
    /// `min_span < 2`, when a restriction name is not in the source image
    /// table, when a requested cluster id is outside the source's cluster
    /// range, when two of the source's images have one name, or when the
    /// source's arrays disagree with one another: the
    /// image arrays differ in length, `cluster_starts` is not a CSR offset
    /// array over the members, a cluster has fewer than two members, a
    /// member-parallel or cluster-parallel array has another length, a
    /// member's image or feature is out of range, or the members' geometry
    /// holds a `NaN`. A value [`crate::read_matches`] returned has none of
    /// these, and neither has a selection of such a value; one built in
    /// memory can.
    ///
    /// The steps, their order and the provenance record are specified in
    /// `specs/core/features/cluster-selection.md`.
    pub fn select_clusters(&self, opts: &ClusterSelect) -> Result<MatchesData, MatchesError> {
        let clusters = self.clusters.as_ref().ok_or_else(|| {
            MatchesError::InvalidFormat(
                "select_clusters requires the cluster backbone; this file stores image_pairs"
                    .into(),
            )
        })?;
        if opts.min_span < 2 {
            return Err(MatchesError::InvalidFormat(format!(
                "min_span must be >= 2 (every written cluster needs >= 2 members), got {}",
                opts.min_span
            )));
        }
        validate_cluster_arrays(self, clusters)?;
        // `restrict_images` finds an image by its name, and the derived image
        // table holds each name once only if the source's does.
        sfmtool_archive_io::validate_unique_image_names(&self.image_names)
            .map_err(MatchesError::InvalidFormat)?;

        let n_img = self.image_names.len();

        // Image restriction: old index -> new index (dense, file order).
        // Every requested name must exist; requests are a set (duplicates
        // collapse).
        let image_map: Option<Vec<Option<u32>>> = match &opts.restrict_images {
            None => None,
            Some(names) => {
                let mut requested: Vec<bool> = vec![false; n_img];
                let index_of: std::collections::HashMap<&str, usize> = self
                    .image_names
                    .iter()
                    .enumerate()
                    .map(|(i, n)| (n.as_str(), i))
                    .collect();
                for name in names {
                    let Some(&i) = index_of.get(name.as_str()) else {
                        return Err(MatchesError::InvalidFormat(format!(
                            "restrict_images name {name:?} is not in the source image table"
                        )));
                    };
                    requested[i] = true;
                }
                let mut map = vec![None; n_img];
                let mut next = 0u32;
                for (i, m) in map.iter_mut().enumerate() {
                    if requested[i] {
                        *m = Some(next);
                        next += 1;
                    }
                }
                Some(map)
            }
        };

        let cp = self.cluster_patches.as_ref();
        let accepted: Option<[bool; 256]> = cp.map(|_| {
            let mut mask = [false; 256];
            for &s in &opts.accepted_statuses {
                mask[s as u8 as usize] = true;
            }
            mask
        });

        let starts = row_major_elements(&clusters.cluster_starts);
        let member_images = row_major_elements(&clusters.member_images);
        let member_features = row_major_elements(&clusters.member_features);
        let n_clusters = starts.len() - 1;

        // Cluster-id restriction: a per-source-cluster keep mask. Requests are
        // a set (duplicates collapse); every id must name a source cluster.
        let cluster_keep: Option<Vec<bool>> = match &opts.restrict_cluster_ids {
            None => None,
            Some(ids) => {
                let mut keep = vec![false; n_clusters];
                for &id in ids {
                    let Some(slot) = keep.get_mut(id as usize) else {
                        return Err(MatchesError::InvalidFormat(format!(
                            "restrict_cluster_ids id {id} is outside the source's \
                             cluster range (0..{n_clusters})"
                        )));
                    };
                    *slot = true;
                }
                Some(keep)
            }
        };

        // Pass 1: member selection and cluster survival.
        let mut out_starts: Vec<u32> = Vec::with_capacity(n_clusters + 1);
        out_starts.push(0);
        let mut kept_members: Vec<u32> = Vec::new(); // source member indexes
        let mut new_reference: Vec<u32> = Vec::new(); // per surviving cluster
        let mut span_images: Vec<u32> = Vec::new(); // scratch
        for c in 0..n_clusters {
            let source_ref = cp.map(|cp| cp.reference_members[c]);
            if source_ref == Some(CLUSTER_REFERENCE_UNREFINABLE) {
                continue;
            }
            if let Some(keep) = &cluster_keep {
                if !keep[c] {
                    continue;
                }
            }
            let (lo, hi) = (starts[c] as usize, starts[c + 1] as usize);
            let sel_start = kept_members.len();
            span_images.clear();
            for m in lo..hi {
                if let Some(mask) = &accepted {
                    if !mask[cp.expect("accepted implies cp").member_status[m] as usize] {
                        continue;
                    }
                }
                let img = member_images[m];
                if let Some(map) = &image_map {
                    if map[img as usize].is_none() {
                        continue;
                    }
                }
                kept_members.push(m as u32);
                if !span_images.contains(&img) {
                    span_images.push(img);
                }
            }
            if (span_images.len() as u32) < opts.min_span {
                kept_members.truncate(sel_start);
                continue;
            }
            // Remap the reference: its new global index when it survived
            // selection, the absent-reference sentinel otherwise.
            let new_ref = match source_ref {
                None => CLUSTER_REFERENCE_UNREFINABLE, // no cluster_patches
                Some(r) => kept_members[sel_start..]
                    .iter()
                    .position(|&m| m == r)
                    .map(|off| (sel_start + off) as u32)
                    .unwrap_or(CLUSTER_REFERENCE_UNREFINABLE),
            };
            if cp.is_some() {
                new_reference.push(new_ref);
            }
            out_starts.push(kept_members.len() as u32);
        }
        let n_out_clusters = out_starts.len() - 1;
        let n_out_members = kept_members.len();

        // Pass 2: gather the member-parallel arrays.
        let out_member_images: Vec<u32> = kept_members
            .iter()
            .map(|&m| {
                let img = member_images[m as usize];
                match &image_map {
                    None => img,
                    Some(map) => map[img as usize].expect("kept member is on a selected image"),
                }
            })
            .collect();
        let out_member_features: Vec<u32> = kept_members
            .iter()
            .map(|&m| member_features[m as usize])
            .collect();
        // The members' detections ride along on the same survival mask, so a
        // selection stays a self-describing cluster file. Absent together
        // for a source built in memory without them.
        let out_member_positions: Option<Array2<f32>> =
            clusters.member_positions.as_ref().map(|src| {
                let mut out = Array2::zeros((n_out_members, 2));
                for (k, &m) in kept_members.iter().enumerate() {
                    out[[k, 0]] = src[[m as usize, 0]];
                    out[[k, 1]] = src[[m as usize, 1]];
                }
                out
            });
        let out_member_affine_shapes: Option<Array3<f32>> =
            clusters.member_affine_shapes.as_ref().map(|src| {
                let mut out = Array3::zeros((n_out_members, 2, 2));
                for (k, &m) in kept_members.iter().enumerate() {
                    for r in 0..2 {
                        for c in 0..2 {
                            out[[k, r, c]] = src[[m as usize, r, c]];
                        }
                    }
                }
                out
            });

        let out_cluster_patches = cp.map(|cp| {
            let gather_f32 = |src: &Array1<f32>| -> Array1<f32> {
                Array1::from_iter(kept_members.iter().map(|&m| src[m as usize]))
            };
            ClusterPatchData {
                reference_members: Array1::from_vec(new_reference.clone()),
                member_status: Array1::from_iter(
                    kept_members.iter().map(|&m| cp.member_status[m as usize]),
                ),
                member_zncc: gather_f32(&cp.member_zncc),
                member_shift_px: gather_f32(&cp.member_shift_px),
                member_consistency_residual: gather_f32(&cp.member_consistency_residual),
                member_cells: cp.member_cells.as_ref().map(|cells| {
                    let members: Vec<usize> = kept_members.iter().map(|&m| m as usize).collect();
                    cells.select(&members)
                }),
                refine_options: cp.refine_options.clone(),
            }
        });

        // Image table: the requested restriction set (file order) or a copy.
        let keep_image = |i: usize| -> bool {
            match &image_map {
                None => true,
                Some(map) => map[i].is_some(),
            }
        };
        let out_image_names: Vec<String> = self
            .image_names
            .iter()
            .enumerate()
            .filter(|(i, _)| keep_image(*i))
            .map(|(_, n)| n.clone())
            .collect();
        let out_feature_tool_hashes: Vec<[u8; 16]> = self
            .feature_tool_hashes
            .iter()
            .enumerate()
            .filter(|(i, _)| keep_image(*i))
            .map(|(_, h)| *h)
            .collect();
        let out_sift_content_hashes: Vec<[u8; 16]> = self
            .sift_content_hashes
            .iter()
            .enumerate()
            .filter(|(i, _)| keep_image(*i))
            .map(|(_, h)| *h)
            .collect();
        let out_feature_counts: Array1<u32> = Array1::from_iter(
            self.feature_counts
                .iter()
                .enumerate()
                .filter(|(i, _)| keep_image(*i))
                .map(|(_, &v)| v),
        );
        let n_out_images = out_image_names.len();
        let mut out_image_dims: Array2<u32> = Array2::zeros((n_out_images, 2));
        let mut row = 0;
        for i in 0..n_img {
            if keep_image(i) {
                out_image_dims[[row, 0]] = self.image_dims[[i, 0]];
                out_image_dims[[row, 1]] = self.image_dims[[i, 1]];
                row += 1;
            }
        }

        // Metadata: inherited, with updated counts/flags and the derivation
        // provenance recorded under matching_options["cluster_selection"].
        // Selecting a selection nests the source's record rather than
        // overwriting it, so the chain still names the archive it came from.
        let source_selection = self
            .metadata
            .matching_options
            .get("cluster_selection")
            .cloned();
        let mut metadata = self.metadata.clone();
        metadata.version = MATCHES_FORMAT_VERSION;
        metadata.image_count = n_out_images as u32;
        metadata.image_pair_count = None;
        metadata.match_count = None;
        metadata.cluster_count = Some(n_out_clusters as u32);
        metadata.cluster_member_count = Some(n_out_members as u32);
        metadata.has_two_view_geometries = false;
        metadata.has_clusters = true;
        metadata.has_cluster_patches = out_cluster_patches.is_some();
        metadata.matching_options.insert(
            "cluster_selection".into(),
            opts.provenance(&self.content_hash.content_xxh128, source_selection),
        );

        Ok(MatchesData {
            metadata,
            content_hash: MatchesContentHash {
                metadata_xxh128: String::new(),
                images_xxh128: String::new(),
                image_pairs_xxh128: None,
                clusters_xxh128: None,
                cluster_patches_xxh128: None,
                two_view_geometries_xxh128: None,
                content_xxh128: String::new(),
            },
            image_names: out_image_names,
            feature_tool_hashes: out_feature_tool_hashes,
            sift_content_hashes: out_sift_content_hashes,
            feature_counts: out_feature_counts,
            image_dims: out_image_dims,
            image_pairs: None,
            clusters: Some(ClustersData {
                cluster_starts: Array1::from_vec(out_starts),
                member_images: Array1::from_vec(out_member_images),
                member_features: Array1::from_vec(out_member_features),
                member_positions: out_member_positions,
                member_affine_shapes: out_member_affine_shapes,
                matcher_options: clusters.matcher_options.clone(),
            }),
            cluster_patches: out_cluster_patches,
            two_view_geometries: None,
        })
    }

    /// `(M, 2)` the file's per-member keypoint positions, at whatever stage
    /// it is at: detections in a matcher output; in a cluster-patches output
    /// the refined position for every member its cascade measured, and the
    /// detection for the rest. `None` for a pairwise file.
    ///
    /// The values are never `NaN`.
    /// [`ClusterPatchData::member_status`] — present exactly when the file is
    /// refined — is what says which reading a row carries and which members
    /// stand.
    pub fn member_positions(&self) -> Option<&Array2<f32>> {
        self.clusters.as_ref()?.member_positions.as_ref()
    }

    /// `(M, 2, 2)` the file's per-member affine shapes, at the same stage and
    /// under the same reading as [`Self::member_positions`]. Each shape maps
    /// the detector's canonical unit frame onto that member's image pixels,
    /// so its column norms are the member's image-space extent.
    pub fn member_affine_shapes(&self) -> Option<&Array3<f32>> {
        self.clusters.as_ref()?.member_affine_shapes.as_ref()
    }

    /// Per-cluster worst (maximum) finite `member_consistency_residual` over
    /// each cluster's members, as `f64`; `f64::INFINITY` for clusters with
    /// no finite residual. `None` when the file lacks the cluster backbone
    /// or the `cluster_patches/` section.
    ///
    /// Errors when the arrays disagree with one another, as
    /// [`Self::select_clusters`] does.
    pub fn cluster_worst_consistency(&self) -> Result<Option<Array1<f64>>, MatchesError> {
        let (Some(clusters), Some(cp)) = (self.clusters.as_ref(), self.cluster_patches.as_ref())
        else {
            return Ok(None);
        };
        validate_cluster_arrays(self, clusters)?;
        let starts = row_major_elements(&clusters.cluster_starts);
        let mut out = Vec::with_capacity(starts.len() - 1);
        for c in 0..starts.len() - 1 {
            let mut worst = f64::INFINITY;
            let mut any = false;
            for m in starts[c] as usize..starts[c + 1] as usize {
                let v = cp.member_consistency_residual[m];
                if v.is_finite() && (!any || f64::from(v) > worst) {
                    worst = f64::from(v);
                    any = true;
                }
            }
            out.push(if any { worst } else { f64::INFINITY });
        }
        Ok(Some(Array1::from_vec(out)))
    }
}

impl ClusterPatchData {
    /// The refinement patch half-width in pixels, read from whichever
    /// `refine_options` key the file carries, by the rule in
    /// `specs/formats/matches-file-format.md` §
    /// "`cluster_patches/metadata.json.zst`". `None` when `refine_options`
    /// carries neither key as a number.
    pub fn refine_radius(&self) -> Option<f64> {
        let opts = self.refine_options.as_object()?;
        if let Some(v) = opts.get("patch_size").and_then(|v| v.as_f64()) {
            return Some(v / 2.0);
        }
        opts.get("radius").and_then(|v| v.as_f64())
    }
}
