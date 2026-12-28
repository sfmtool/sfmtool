// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Merging the edges several reconstructions store.

use std::collections::HashSet;

use crate::SfmrReconstruction;
use sfmtool_sfmr_format::{
    AnnotationsData, EdgeAnnotationRow, EdgeAnnotationsData, EDGE_MIN_VERTEX_COUNT,
};

use super::{merged_image_indexes, MergePointsAndTracksError};

/// The annotations of several reconstructions merged into one set, and what
/// was left out. The value of [`merge_annotations`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MergedAnnotations {
    /// The merged annotations, their image indexes those of the merged
    /// images: the first input's edges in order, then each later input's
    /// edges that were added. No kind is present when no edge is kept.
    pub annotations: AnnotationsData,
    /// Number of edges left out because an earlier input holds the same edge.
    pub repeated: usize,
    /// Number of vertices dropped because their image is in no entry of the
    /// image mapping. The vertices of an edge counted in
    /// [`Self::dropped_edges`] that were in a mapped image are not counted.
    pub dropped_vertices: usize,
    /// Number of edges dropped because fewer than
    /// [`EDGE_MIN_VERTEX_COUNT`] of their vertices were in a mapped image.
    pub dropped_edges: usize,
}

/// Merge the edges of `reconstructions`, mapping each vertex's image index
/// through `image_mapping`, which has the layout
/// [`super::merge_points_and_tracks`] takes.
///
/// A vertex keeps its pixel, its tangent and its side flags, which are all
/// stated in its image's own pixel axes. A vertex whose image is in no entry
/// of `image_mapping` is dropped, and an edge left with fewer than
/// [`EDGE_MIN_VERTEX_COUNT`] vertices is dropped whole, as
/// `SfmrReconstruction::subset_by_image_indices` drops them; both are counted
/// in the result.
///
/// Two edges are the same edge when they have the same vertices in the same
/// order: each vertex in the same merged image, with the same pixel and
/// tangent, their `float32` values compared exactly, and the same side flags.
/// The labels are not compared. An edge of a later input that an earlier
/// input also holds is left out and counted in
/// [`MergedAnnotations::repeated`], and the earlier edge keeps its label.
/// Every other edge is added, also one that has the vertices of an earlier
/// edge in the opposite order, or with other tangents or flags, or only some
/// of them. Edges of one input are never compared with each other.
///
/// # Errors
///
/// [`MergePointsAndTracksError::ReconstructionIndexOutOfRange`] and
/// [`MergePointsAndTracksError::ImageIndexOutOfRange`] when `image_mapping`
/// names a reconstruction or an image that does not exist.
pub fn merge_annotations(
    reconstructions: &[&SfmrReconstruction],
    image_mapping: &[Vec<(usize, u32)>],
) -> Result<MergedAnnotations, MergePointsAndTracksError> {
    let merged_images = merged_image_indexes(reconstructions, image_mapping)?;
    let mut merged = MergedAnnotations::default();
    let mut kept: Vec<EdgeAnnotationRow> = Vec::new();
    let mut earlier: HashSet<Vec<VertexKey>> = HashSet::new();

    for (recon_idx, recon) in reconstructions.iter().enumerate() {
        let Some(edge) = &recon.image_set.annotations.edge else {
            continue;
        };
        let mut added = Vec::new();
        for mut row in edge.rows() {
            let before = row.vertices.len();
            row.vertices
                .retain_mut(|vertex| match merged_images[recon_idx].get(&vertex.image) {
                    Some(&image) => {
                        vertex.image = image;
                        true
                    }
                    None => false,
                });
            merged.dropped_vertices += before - row.vertices.len();
            if row.vertices.len() < EDGE_MIN_VERTEX_COUNT {
                merged.dropped_edges += 1;
                continue;
            }
            let key = edge_key(&row);
            if earlier.contains(&key) {
                merged.repeated += 1;
                continue;
            }
            added.push(key);
            kept.push(row);
        }
        // Indexed only now, so that edges of one input are not compared with
        // each other.
        earlier.extend(added);
    }

    if !kept.is_empty() {
        merged.annotations.edge = Some(EdgeAnnotationsData::from_rows(&kept));
    }
    Ok(merged)
}

/// What identifies one vertex: its image, the bits of its pixel and of its
/// tangent, and its two side flags.
type VertexKey = (u32, [u32; 2], [u32; 2], bool, bool);

/// What identifies `row`: its vertices' keys in order.
fn edge_key(row: &EdgeAnnotationRow) -> Vec<VertexKey> {
    row.vertices
        .iter()
        .map(|v| {
            (
                v.image,
                v.xy.map(f32::to_bits),
                v.tangent_xy.map(f32::to_bits),
                v.surface_left,
                v.surface_right,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests;
