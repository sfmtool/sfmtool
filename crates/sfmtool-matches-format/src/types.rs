// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Data types for the `.matches` file format.

use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

use ndarray::{Array1, Array2, Array3};
use serde::{Deserialize, Serialize};
use sfmtool_archive_io::version_no_longer_read_message;
use thiserror::Error;

use crate::cells::MemberCellData;

/// Errors that can occur when reading or writing `.matches` files.
#[derive(Error, Debug)]
pub enum MatchesError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("{operation} '{path}': {source}")]
    IoPath {
        operation: &'static str,
        path: PathBuf,
        source: std::io::Error,
    },

    /// What is wrong with the file at `path`, as `source` says. The readers
    /// and [`crate::verify_matches`] return an error whose own message does not
    /// name the file inside this one.
    #[error("Failed to read '{path}': {source}")]
    InFile {
        /// The file.
        path: PathBuf,
        /// The error, never itself an `InFile`.
        source: Box<MatchesError>,
    },

    #[error("ZIP error: {0}")]
    Zip(#[from] zip::result::ZipError),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Invalid format: {0}")]
    InvalidFormat(String),

    #[error("Shape mismatch: {0}")]
    ShapeMismatch(String),

    /// A file of a version some release wrote and this build no longer reads,
    /// below [`MATCHES_OLDEST_READ_VERSION`]. The message names the last
    /// release that reads it, [`MATCHES_LAST_RELEASE_READING_OLDER_VERSIONS`],
    /// so the user can upgrade the workspace with that release.
    #[error(
        "{}",
        version_no_longer_read_message(
            path,
            ".matches",
            *version,
            MATCHES_OLDEST_READ_VERSION,
            MATCHES_LAST_RELEASE_READING_OLDER_VERSIONS
        )
    )]
    VersionNoLongerRead {
        /// The file.
        path: PathBuf,
        /// Its `metadata.version`.
        version: u32,
    },
}

sfmtool_archive_io::impl_from_archive_io_error!(MatchesError);
sfmtool_archive_io::impl_archive_file_error!(MatchesError, kept: VersionNoLongerRead);

/// Workspace contents configuration (mirrors `.sfm-workspace.json`).
pub use sfmtool_archive_io::WorkspaceContents;

/// Workspace metadata embedded in the `.matches` top-level metadata.
///
/// Same structure as in `.sfmr` files — identifies the workspace and
/// feature extraction configuration.
pub use sfmtool_archive_io::WorkspaceMetadata;

/// Current `.matches` format version. [`crate::write_matches`] always writes
/// this version; [`crate::read_matches`] accepts every version from
/// [`MATCHES_OLDEST_READ_VERSION`] to this one. See
/// `specs/formats/matches-file-format.md` § "Format versions".
pub const MATCHES_FORMAT_VERSION: u32 = 10;

/// The oldest `.matches` format version a reader accepts. A file of an older
/// version that a release wrote is refused with
/// [`MatchesError::VersionNoLongerRead`].
pub const MATCHES_OLDEST_READ_VERSION: u32 = 10;

/// The last sfmtool release whose readers accept the `.matches` versions below
/// [`MATCHES_OLDEST_READ_VERSION`], which a refusal of such a file names.
pub const MATCHES_LAST_RELEASE_READING_OLDER_VERSIONS: &str = "0.4.1";

/// Conjugate a relative camera pose (`cam2_from_cam1`) with the camera-frame
/// flip `S = diag(1, −1, −1)`: `R' = S·R·S`, `t' = S·t`.
///
/// In quaternion terms, conjugating by the 180°-about-X rotation negates the
/// y and z components: `(w, x, y, z) → (w, x, −y, −z)`; the translation's y
/// and z flip likewise. Involutive, so the same function maps COLMAP ↔
/// canonical in both directions.
///
/// This is a local copy of the relative-pose case of
/// `sfmtool_core::geometry::convention::relative_pose_conjugate_s`
/// (the single source of truth for the convention math): `sfmtool-matches-format`
/// sits below `sfmtool-core` in the crate graph and cannot depend on it, and
/// the operation is an exact component permutation with no rotation-matrix
/// round trip, so duplicating it here is loss-free.
pub fn s_conjugate_relative_pose(quaternion_wxyz: &mut [f64; 4], translation_xyz: &mut [f64; 3]) {
    quaternion_wxyz[2] = -quaternion_wxyz[2];
    quaternion_wxyz[3] = -quaternion_wxyz[3];
    translation_xyz[1] = -translation_xyz[1];
    translation_xyz[2] = -translation_xyz[2];
}

/// Top-level metadata from `metadata.json.zst`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchesMetadata {
    /// Format version. The current version is [`MATCHES_FORMAT_VERSION`].
    pub version: u32,
    /// Type of matching used (e.g., "exhaustive", "sequential", "vocab_tree",
    /// "spatial", "transitive", "custom").
    pub matching_method: String,
    /// Tool that produced the matches (e.g., "colmap").
    pub matching_tool: String,
    /// Version string of the matching tool.
    pub matching_tool_version: String,
    /// Method-specific parameters. Contents depend on `matching_method`
    /// and `matching_tool`.
    pub matching_options: BTreeMap<String, serde_json::Value>,
    /// Workspace reference for relocatability.
    pub workspace: WorkspaceMetadata,
    /// ISO 8601 timestamp with timezone.
    pub timestamp: String,
    /// Number of images referenced.
    pub image_count: u32,
    /// Number of image pairs with matches. Present exactly when the file
    /// stores the pairwise backbone (`image_pairs/`); cluster-bearing files
    /// carry `cluster_count` / `cluster_member_count` instead.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_pair_count: Option<u32>,
    /// Total number of matches across all pairs. Present exactly when the
    /// file stores the pairwise backbone.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub match_count: Option<u32>,
    /// Number of clusters. Present exactly when the file stores the cluster
    /// backbone (`clusters/`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cluster_count: Option<u32>,
    /// Total number of cluster members. Present exactly when the file stores
    /// the cluster backbone.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cluster_member_count: Option<u32>,
    /// Whether the optional two-view geometries section is present (pairwise
    /// backbone only).
    pub has_two_view_geometries: bool,
    /// Whether the file stores the cluster backbone (`clusters/`) instead of
    /// the pairwise backbone (`image_pairs/`).
    ///
    /// Required in a file's `metadata.json`, which the reader checks before it
    /// deserialises; a value built in memory may leave it out, and is then a
    /// pairwise value.
    #[serde(default)]
    pub has_clusters: bool,
    /// Whether the optional `cluster_patches/` enrichment section is present
    /// (requires `has_clusters`).
    ///
    /// Required in a file's `metadata.json`, as [`Self::has_clusters`] is.
    #[serde(default)]
    pub has_cluster_patches: bool,
}

/// Content integrity hashes from `content_hash.json.zst`.
///
/// All hash values are plain 32-character lowercase hex strings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchesContentHash {
    pub metadata_xxh128: String,
    pub images_xxh128: String,
    /// Present exactly when the file stores the pairwise backbone.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_pairs_xxh128: Option<String>,
    /// Present exactly when the file stores the cluster backbone.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clusters_xxh128: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cluster_patches_xxh128: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub two_view_geometries_xxh128: Option<String>,
    pub content_xxh128: String,
}

/// Two-view geometry configuration type (COLMAP semantics).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TwoViewGeometryConfig {
    Undefined,
    Degenerate,
    Calibrated,
    Uncalibrated,
    Planar,
    PlanarOrPanoramic,
    Panoramic,
    Multiple,
    WatermarkClean,
    WatermarkBad,
}

impl TwoViewGeometryConfig {
    /// Convert to the canonical string representation used in the file format.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Undefined => "undefined",
            Self::Degenerate => "degenerate",
            Self::Calibrated => "calibrated",
            Self::Uncalibrated => "uncalibrated",
            Self::Planar => "planar",
            Self::PlanarOrPanoramic => "planar_or_panoramic",
            Self::Panoramic => "panoramic",
            Self::Multiple => "multiple",
            Self::WatermarkClean => "watermark_clean",
            Self::WatermarkBad => "watermark_bad",
        }
    }
}

impl FromStr for TwoViewGeometryConfig {
    type Err = MatchesError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "undefined" => Ok(Self::Undefined),
            "degenerate" => Ok(Self::Degenerate),
            "calibrated" => Ok(Self::Calibrated),
            "uncalibrated" => Ok(Self::Uncalibrated),
            "planar" => Ok(Self::Planar),
            "planar_or_panoramic" => Ok(Self::PlanarOrPanoramic),
            "panoramic" => Ok(Self::Panoramic),
            "multiple" => Ok(Self::Multiple),
            "watermark_clean" => Ok(Self::WatermarkClean),
            "watermark_bad" => Ok(Self::WatermarkBad),
            _ => Err(MatchesError::InvalidFormat(format!(
                "Unknown TwoViewGeometryConfig: {s:?}"
            ))),
        }
    }
}

impl fmt::Display for TwoViewGeometryConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Two-view geometries section metadata from `two_view_geometries/metadata.json.zst`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TvgMetadata {
    pub image_pair_count: u32,
    pub inlier_count: u32,
    pub verification_tool: String,
    pub verification_options: BTreeMap<String, serde_json::Value>,
}

/// Optional two-view geometry data.
#[derive(Debug)]
pub struct TwoViewGeometryData {
    pub metadata: TvgMetadata,
    /// Unique config type strings that appear in this file.
    pub config_types: Vec<TwoViewGeometryConfig>,
    /// `(P,)` index into `config_types` for each pair.
    pub config_indexes: Array1<u8>,
    /// `(P,)` number of geometrically verified inlier matches per pair.
    pub inlier_counts: Array1<u32>,
    /// `(I, 2)` inlier feature index pairs, flat concatenation across all pairs.
    pub inlier_feature_indexes: Array2<u32>,
    /// `(P, 3, 3)` fundamental matrices, row-major.
    pub f_matrices: Array3<f64>,
    /// `(P, 3, 3)` essential matrices, row-major.
    pub e_matrices: Array3<f64>,
    /// `(P, 3, 3)` homography matrices, row-major.
    pub h_matrices: Array3<f64>,
    /// `(P, 4)` relative rotation quaternions in WXYZ format
    /// (`cam2_from_cam1`, canonical camera convention).
    pub quaternions_wxyz: Array2<f64>,
    /// `(P, 3)` relative translation vectors (`cam2_from_cam1`, canonical
    /// camera convention).
    pub translations_xyz: Array2<f64>,
}

/// The pairwise correspondence backbone (`image_pairs/` section).
#[derive(Debug)]
pub struct PairsData {
    /// `(P, 2)` image index pairs, `idx_i < idx_j`, sorted lexicographically.
    pub image_index_pairs: Array2<u32>,
    /// `(P,)` number of matches per pair. `sum == match_count`.
    pub match_counts: Array1<u32>,
    /// `(M, 2)` feature index pairs, flat concatenation across all image pairs.
    pub match_feature_indexes: Array2<u32>,
    /// `(M,)` L2 descriptor distance per match.
    pub match_descriptor_distances: Array1<f32>,
}

/// The cluster correspondence backbone (`clusters/` section): groups of SIFT
/// features across images that are likely co-observations of one surface
/// point, in CSR layout. Cluster `c` owns members
/// `cluster_starts[c]..cluster_starts[c+1]`.
#[derive(Debug)]
pub struct ClustersData {
    /// `(C+1,)` CSR offsets into the member arrays. `cluster_starts[0] == 0`,
    /// non-decreasing, final value equals the member count `M`.
    pub cluster_starts: Array1<u32>,
    /// `(M,)` index into `images/names.json.zst` per member.
    pub member_images: Array1<u32>,
    /// `(M,)` feature index in that image's `.sift` file per member.
    pub member_features: Array1<u32>,
    /// `(M, 2)` the member's keypoint position in source-image pixels **at
    /// this file's stage**: the detection, copied verbatim (same `f32` bits,
    /// no dtype round trip) from row `member_features[k]` of its image's
    /// `.sift` `features/positions_xy`, in a matcher output; the refined
    /// absolute position in a `sfm cluster-patches` output — for the members
    /// its cascade measured, with the detection left in place for those it
    /// never fitted. Never `NaN`: [`ClusterPatchData::member_status`] is what
    /// says which a row is, and which members stand.
    ///
    /// Required in a cluster file — [`crate::write_matches`] requires it and
    /// the reader reads it — so `None` only for a pairwise file or a
    /// [`MatchesData`] built in memory. Present
    /// exactly when [`Self::member_affine_shapes`] is: the two are one
    /// member's geometry and are written and read together.
    pub member_positions: Option<Array2<f32>>,
    /// `(M, 2, 2)` the member's affine shape at the same stage as
    /// [`Self::member_positions`], under the same rules — the map from the
    /// detector's canonical unit frame onto the member's image pixels, so its
    /// column norms are the member's image-space extent. The detector's own
    /// shape (verbatim from `features/affine_shapes`) at the detection stage;
    /// the refined absolute shape `S = W·S_ref` where the cascade measured
    /// one, with the reference member's own row holding `S_ref`, so the
    /// reference→member warp is recoverable as `W = S·S_ref⁻¹`.
    pub member_affine_shapes: Option<Array3<f32>>,
    /// Matcher options recorded in `clusters/metadata.json.zst`
    /// (e.g. `d`, `alpha`, `min_size`, `preset`).
    pub matcher_options: serde_json::Value,
}

/// What [`crate::write_clusters_matches`] writes: a clusters file, the
/// `.matches` file a cluster matcher outputs, with the cluster backbone and no
/// other section.
///
/// It holds the values the caller chooses or reads from the `.sift` files and
/// leaves out what the writer derives from them: the format version, the
/// image, cluster and member counts, and the `has_*` flags. The image arrays
/// are in corpus order, the order [`ClustersData::member_images`] indexes, and
/// `clusters` must carry the members' geometry
/// ([`ClustersData::member_positions`] and
/// [`ClustersData::member_affine_shapes`]).
#[derive(Debug)]
pub struct ClustersMatchesData {
    /// The matcher's name, recorded as `metadata.matching_method` (`"cluster"`
    /// for `sfm match --cluster`).
    pub matching_method: String,
    /// The tool that ran the matcher (e.g. `"sfmtool"`).
    pub matching_tool: String,
    /// Version string of the matching tool.
    pub matching_tool_version: String,
    /// The matcher's parameters, recorded as `metadata.matching_options`.
    pub matching_options: BTreeMap<String, serde_json::Value>,
    /// Workspace reference for relocatability.
    pub workspace: WorkspaceMetadata,
    /// ISO 8601 timestamp with timezone.
    pub timestamp: String,
    /// Image paths relative to the workspace directory (POSIX format), each
    /// once. Their number is the file's image count.
    pub image_names: Vec<String>,
    /// `N` x 16-byte XXH128 hashes identifying the feature extraction tool.
    pub feature_tool_hashes: Vec<[u8; 16]>,
    /// `N` x 16-byte XXH128 hashes of the `.sift` file contents.
    pub sift_content_hashes: Vec<[u8; 16]>,
    /// `(N,)` feature count per image as used to build the clusters; every
    /// member's feature index is below its image's count.
    pub feature_counts: Array1<u32>,
    /// `(N, 2)` per-image pixel dimensions (width, height), each ≥ 1.
    pub image_dims: Array2<u32>,
    /// The cluster backbone.
    pub clusters: ClustersData,
}

/// Sentinel in `ClusterPatchData::reference_members` for a cluster that
/// could not be refined (no usable reference member).
pub const CLUSTER_REFERENCE_UNREFINABLE: u32 = u32::MAX;

/// Per-member status in the `cluster_patches/` section — the meaning behind a
/// `cluster_patches/member_status` code.
///
/// The stored code is an index into the `member_status_names` legend in
/// `cluster_patches/metadata.json`, not a number the format fixes. [`crate::read_matches`] resolves every code
/// through the file's legend and hands back the **canonical** numbering this
/// enum's discriminants define, and [`crate::write_matches`] states that same
/// canonical legend ([`Self::NAMES`]). So in memory there is one numbering,
/// and [`ClusterPatchData::member_status`] holds these discriminants.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ClusterMemberStatus {
    /// The cluster's reference member (identity affine, ZNCC 1.0).
    Reference = 0,
    /// Refined and vetted successfully.
    Kept = 1,
    /// Rejected: achieved ZNCC below the acceptance threshold.
    RejectedLowZncc = 2,
    /// Rejected: translation drifted too far from the SIFT seed.
    RejectedShift = 3,
    /// Outscored by another kept member in the same image, or shares the
    /// reference's image.
    DuplicateImage = 4,
    /// Not evaluated: degenerate shape, template/seed support out of frame,
    /// or the cluster itself was unrefinable.
    NotEvaluated = 5,
    /// Rejected: the member's own patch does not pin a position, its ZNCC
    /// self-similarity radius is above the member gate's bar (excluded before
    /// reference selection and refinement). Files written before the gate
    /// read the radius set this status from an earlier score of the same
    /// patch, the curvature of its self-similarity at the peak.
    RejectedUnlocalizable = 6,
    /// Rejected: the member passed the refinement's ZNCC and shift gates, but
    /// its own patch read again at the refined shape and position does not
    /// pin a position: its ZNCC self-similarity radius there is above the
    /// member gate's bar.
    RejectedUnlocalizableRefined = 7,
    /// Rejected: the member passed the refinement's ZNCC and shift gates, but
    /// more cells of a three-by-three split of its own patch at the refined
    /// shape and position read the largest ZNCC self-similarity radius than
    /// the bar allows.
    RejectedUnlocalizableCells = 8,
}

impl ClusterMemberStatus {
    /// Every status this format defines, in canonical order: a status's
    /// position here is its discriminant, and this is the legend a writer
    /// states and a reader normalises onto.
    pub const ALL: [ClusterMemberStatus; 9] = [
        Self::Reference,
        Self::Kept,
        Self::RejectedLowZncc,
        Self::RejectedShift,
        Self::DuplicateImage,
        Self::NotEvaluated,
        Self::RejectedUnlocalizable,
        Self::RejectedUnlocalizableRefined,
        Self::RejectedUnlocalizableCells,
    ];

    /// The canonical `member_status_names` legend, one name per entry of
    /// [`Self::ALL`].
    pub const NAMES: [&'static str; 9] = [
        "reference",
        "kept",
        "rejected_low_zncc",
        "rejected_shift",
        "duplicate_image",
        "not_evaluated",
        "rejected_unlocalizable",
        "rejected_unlocalizable_refined",
        "rejected_unlocalizable_cells",
    ];

    /// The canonical lowercase name used in metadata JSON (the
    /// `member_status_names` legend and the cluster-selection provenance) and
    /// the spec's status listing.
    pub fn as_str(&self) -> &'static str {
        Self::NAMES[*self as usize]
    }

    /// Decode a stored discriminant; `None` when out of range.
    pub fn from_u8(value: u8) -> Option<Self> {
        Self::ALL.get(value as usize).copied()
    }

    /// Whether the refinement measured the member: its row in the backbone's
    /// geometry is the refinement's answer rather than the detection. True
    /// for the reference (whose answer is its detection), a kept member, and
    /// every status that rejects a member after its fit (low ZNCC, shift, and
    /// the two gates read at the refined shape); false for a member the
    /// refinement never fitted.
    pub fn is_measured(self) -> bool {
        matches!(
            self,
            Self::Reference
                | Self::Kept
                | Self::RejectedLowZncc
                | Self::RejectedShift
                | Self::RejectedUnlocalizableRefined
                | Self::RejectedUnlocalizableCells
        )
    }
}

impl FromStr for ClusterMemberStatus {
    type Err = MatchesError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|status| status.as_str() == s)
            .ok_or_else(|| {
                MatchesError::InvalidFormat(format!("Unknown ClusterMemberStatus: {s:?}"))
            })
    }
}

impl fmt::Display for ClusterMemberStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The canonical code each name of a `*_names` legend denotes, in the order
/// given: entry `i` is the canonical code that stored code `i` stands for.
///
/// `key` is the legend's metadata key, used in the messages, and `canonical`
/// is the format's own list of names, whose positions are the canonical codes.
/// A legend has to name at least one value, name only values the format
/// defines, and name each of them once: a repeat would give one value two
/// codes. Read and verify both resolve their codes through a legend this
/// accepted.
pub(crate) fn parse_legend<S: AsRef<str>>(
    key: &str,
    names: &[S],
    canonical: &[&str],
) -> Result<Vec<u8>, String> {
    if names.is_empty() {
        return Err(format!("{key} is empty, so it names no value at all"));
    }
    let mut legend: Vec<u8> = Vec::with_capacity(names.len());
    for (i, name) in names.iter().enumerate() {
        let name = name.as_ref();
        let code = canonical
            .iter()
            .position(|known| *known == name)
            .ok_or_else(|| format!("{key}[{i}] is {name:?}, not one of {canonical:?}"))?
            as u8;
        if legend.contains(&code) {
            return Err(format!(
                "{key}[{i}] repeats {name:?}, which already has a code"
            ));
        }
        legend.push(code);
    }
    Ok(legend)
}

/// The names of the `key` legend in `cp_meta`, or `None` when the key is
/// absent; an error when it is present but is not a list of strings.
pub(crate) fn legend_names(
    cp_meta: &serde_json::Value,
    key: &str,
) -> Result<Option<Vec<String>>, String> {
    let Some(value) = cp_meta.get(key) else {
        return Ok(None);
    };
    value
        .as_array()
        .and_then(|items| {
            items
                .iter()
                .map(|v| Some(v.as_str()?.to_string()))
                .collect::<Option<Vec<String>>>()
        })
        .map(Some)
        .ok_or_else(|| {
            format!("cluster_patches/metadata.json's {key} is {value}, not a list of names")
        })
}

/// Rewrite stored codes in place onto the canonical numbering, resolving each
/// through `legend` (as [`parse_legend`] returns it).
///
/// A code past the legend's end is the one thing a legend cannot explain, so it
/// is rejected rather than guessed at; the codes are left untouched then.
/// `locate` names the element at a flat index for the message.
pub(crate) fn normalize_codes(
    codes: &mut [u8],
    legend: &[u8],
    locate: impl Fn(usize) -> String,
) -> Result<(), String> {
    if let Some((k, &code)) = codes
        .iter()
        .enumerate()
        .find(|(_, &code)| code as usize >= legend.len())
    {
        return Err(format!(
            "{} is {code}, past the {} names its legend gives",
            locate(k),
            legend.len()
        ));
    }
    for code in codes.iter_mut() {
        *code = legend[*code as usize];
    }
    Ok(())
}

/// The legend a file's `member_status` codes index, read from its
/// `cluster_patches/metadata.json`, as the canonical [`ClusterMemberStatus`]
/// code each stored code stands for.
///
/// The metadata must carry `member_status_names`. The legend rides inside that
/// metadata entry, which is hashed into the `cluster_patches` section digest,
/// so it is covered by the same integrity envelope as the column it describes.
pub(crate) fn read_member_status_legend(cp_meta: &serde_json::Value) -> Result<Vec<u8>, String> {
    let names = legend_names(cp_meta, "member_status_names")?.ok_or_else(|| {
        "cluster_patches/metadata.json carries no member_status_names to read the \
         member_status codes through"
            .to_string()
    })?;
    parse_legend("member_status_names", &names, &ClusterMemberStatus::NAMES)
}

/// Rewrite stored `member_status` codes in place onto the canonical numbering,
/// resolving each through `legend` (from [`read_member_status_legend`]).
pub(crate) fn normalize_member_statuses(codes: &mut [u8], legend: &[u8]) -> Result<(), String> {
    normalize_codes(codes, legend, |k| format!("member_status[{k}]"))
}

/// Optional cluster-patch enrichment (`cluster_patches/` section; requires
/// the cluster backbone). Arrays parallel the clusters' member arrays.
///
/// This section is the vetting evidence — which member is each cluster's
/// reference, what became of every other, and the signals behind those
/// verdicts. The geometry the refinement produced is not here: it goes into
/// the backbone's [`ClustersData::member_positions`] /
/// [`ClustersData::member_affine_shapes`], which a cluster file carries at
/// every stage, so there is one position and one shape per member in a file
/// and [`Self::member_status`] says what each one means.
#[derive(Debug)]
pub struct ClusterPatchData {
    /// `(C,)` global member index of each cluster's reference member;
    /// [`CLUSTER_REFERENCE_UNREFINABLE`] when the cluster could not be
    /// refined.
    pub reference_members: Array1<u32>,
    /// `(M,)` [`ClusterMemberStatus`] discriminants — the authority on what
    /// each of the backbone's geometry rows means: the rows of a status for
    /// which [`ClusterMemberStatus::is_measured`] holds are the refinement's
    /// own measurement, and the rest are the detection it never displaced.
    pub member_status: Array1<u8>,
    /// `(M,)` achieved windowed ZNCC vs the reference (NaN where not
    /// evaluated).
    pub member_zncc: Array1<f32>,
    /// `(M,)` translation drift in pixels from the SIFT seed (NaN where not
    /// evaluated).
    pub member_shift_px: Array1<f32>,
    /// `(M,)` warp-consistency residual: the member's relative misfit
    /// against the jointly-fitted weak-perspective factorization of all
    /// cluster warps (`‖M_k·T_c − J‖_F / ‖J‖_F`; lower = more consistent, 0
    /// = perfect; NaN where the member did not participate). A signal, not
    /// a gate — consumers pick their own threshold, mirroring how
    /// `member_zncc` enables re-vetting. See
    /// `specs/core/patch/cluster-warp-consistency.md`.
    pub member_consistency_residual: Array1<f32>,
    /// The piecewise refinement's per-cell columns, or `None` when the file
    /// carries none: one whose refinement did not run the piecewise stage.
    pub member_cells: Option<MemberCellData>,
    /// Refinement options recorded in `cluster_patches/metadata.json.zst`.
    pub refine_options: serde_json::Value,
}

/// Primary data structure for `.matches` files.
///
/// Each field corresponds to a file in the archive. This is the primary
/// type for I/O. Exactly one of `image_pairs` / `clusters` is present (the
/// correspondence backbone); `cluster_patches` requires `clusters`, and
/// `two_view_geometries` requires `image_pairs`.
#[derive(Debug)]
pub struct MatchesData {
    pub metadata: MatchesMetadata,
    pub content_hash: MatchesContentHash,

    // Images
    /// Image paths relative to workspace directory (POSIX format), each once:
    /// the writer and the reader refuse a repeated name.
    pub image_names: Vec<String>,
    /// `N` x 16-byte XXH128 hashes identifying feature extraction tool.
    pub feature_tool_hashes: Vec<[u8; 16]>,
    /// `N` x 16-byte XXH128 hashes of `.sift` file contents.
    pub sift_content_hashes: Vec<[u8; 16]>,
    /// `(N,)` feature count per image as used during matching.
    pub feature_counts: Array1<u32>,
    /// `(N, 2)` per-image pixel dimensions (width, height), each ≥ 1.
    pub image_dims: Array2<u32>,

    /// Pairwise backbone. Exactly one of `image_pairs` / `clusters` is `Some`.
    pub image_pairs: Option<PairsData>,
    /// Cluster backbone. Exactly one of `image_pairs` / `clusters` is `Some`.
    pub clusters: Option<ClustersData>,
    /// Optional cluster-patch enrichment; requires `clusters`.
    pub cluster_patches: Option<ClusterPatchData>,
    /// Optional two-view geometries; requires `image_pairs`.
    pub two_view_geometries: Option<TwoViewGeometryData>,
}

/// Why a file states no single image resolution — see
/// [`MatchesData::shared_image_dims`].
///
/// Each variant is a property of the file, so a caller that needs one shared
/// camera can report which of the two situations it met without re-walking
/// `image_dims` itself.
#[derive(Error, Clone, Debug, PartialEq, Eq)]
pub enum SharedDimsError {
    /// The file names no images, so there is nothing to read a resolution
    /// from.
    #[error("this .matches file names no images")]
    NoImages,

    /// Two images carry different dimensions.
    #[error("{image} is {}x{}, not the {}x{} of the first image", found.0, found.1, expected.0, expected.1)]
    Mixed {
        /// The first image's dimensions, which every image must share.
        expected: (u32, u32),
        /// The dimensions of the first image that disagrees.
        found: (u32, u32),
        /// That image's name (or `image {index}` when the name is missing).
        image: String,
    },
}

impl MatchesData {
    /// The one `(width, height)` every image of this file carries.
    ///
    /// The uniformity reading lives here, once, so that a caller estimating a
    /// single shared camera never has to take `image_dims[0]` and hope: a
    /// file whose images differ in resolution states no such pair, and says
    /// which image is the first to disagree ([`SharedDimsError`]).
    pub fn shared_image_dims(&self) -> Result<(u32, u32), SharedDimsError> {
        if self.image_names.is_empty() {
            return Err(SharedDimsError::NoImages);
        }
        let mut rows = self.image_dims.rows().into_iter();
        let first = rows.next().ok_or(SharedDimsError::NoImages)?;
        let expected = (first[0], first[1]);
        for (i, row) in rows.enumerate() {
            let found = (row[0], row[1]);
            if found != expected {
                return Err(SharedDimsError::Mixed {
                    expected,
                    found,
                    // The dimension rows are parallel to the image table; `i`
                    // counts from the second row, which is image 1.
                    image: self
                        .image_names
                        .get(i + 1)
                        .cloned()
                        .unwrap_or_else(|| format!("image {}", i + 1)),
                });
            }
        }
        Ok(expected)
    }
}
