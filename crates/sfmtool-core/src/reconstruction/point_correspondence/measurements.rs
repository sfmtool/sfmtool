// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Merging the distance measurements of several reconstructions.

use std::collections::HashMap;

use crate::SfmrReconstruction;
use sfmtool_sfmr_format::{
    DistanceMeasurementEndpoint, DistanceMeasurementRow, DistanceMeasurementsData, MeasurementsData,
};

use super::{merged_image_indexes, MergePointsAndTracksError};

/// Two stated lengths, in metres, are the same when they differ by at most
/// this fraction of the larger. A length is a `float32` in its row's unit, so
/// one length given in two units differs by about `1e-7` of itself.
const SAME_LENGTH_RELATIVE_TOLERANCE: f64 = 1e-6;

/// The measurements of several reconstructions merged into one set, and what
/// was left out. The value of [`merge_measurements`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MergedMeasurements {
    /// The merged measurements, their image indexes those of the merged
    /// images: the first input's rows in order, then each later input's rows
    /// that were added. No kind is present when no input has a measurement.
    pub measurements: MeasurementsData,
    /// Number of rows left out because an earlier input holds the same
    /// measurement.
    pub repeated: usize,
    /// The rows left out because an earlier input states another length
    /// between the same two pixels.
    pub conflicts: Vec<MeasurementConflict>,
    /// Number of rows left out because one of their images is in no entry of
    /// the image mapping.
    pub unmapped: usize,
}

/// A measurement [`merge_measurements`] left out because an earlier input
/// states another length between the same two pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasurementConflict {
    /// The input the row left out is from.
    pub recon_idx: usize,
    /// The row left out, its images those of the merge.
    pub left_out: DistanceMeasurementRow,
    /// The input that states the length kept.
    pub kept_recon_idx: usize,
    /// The row kept.
    pub kept: DistanceMeasurementRow,
}

/// Merge the distance measurements of `reconstructions`, mapping each row's
/// image indexes through `image_mapping`, which has the layout
/// [`super::merge_points_and_tracks`] takes.
///
/// A measurement is a stated length between two pixels, so two rows with both
/// endpoints present are the same measurement when they join the same two
/// pixels of the same two merged images, in either order. A row of a later
/// input is compared with the rows kept from the earlier ones:
///
/// - no earlier row joins its two pixels: it is added;
/// - an earlier one states the same length, in whatever unit, or it states
///   none itself: it is left out and counted in
///   [`MergedMeasurements::repeated`], and the earlier row keeps its label;
/// - the earlier ones state no length and it does: the earlier row takes its
///   length and unit, and it is counted in `repeated`;
/// - an earlier one states another length: it is left out and listed in
///   [`MergedMeasurements::conflicts`].
///
/// A row with an absent endpoint does not say which measurement it is, so it
/// is a repeat only of an earlier row equal to it in every column. Rows of one
/// input are never compared with each other, so an input that states a length
/// twice keeps both rows, also where the first of them gave its length to an
/// earlier row. A stated length is a physical one in its row's own
/// unit, so it is copied whatever `world_space_unit` the inputs declare.
///
/// # Errors
///
/// [`MergePointsAndTracksError::ReconstructionIndexOutOfRange`] and
/// [`MergePointsAndTracksError::ImageIndexOutOfRange`] when `image_mapping`
/// names a reconstruction or an image that does not exist.
pub fn merge_measurements(
    reconstructions: &[&SfmrReconstruction],
    image_mapping: &[Vec<(usize, u32)>],
) -> Result<MergedMeasurements, MergePointsAndTracksError> {
    let merged_images = merged_image_indexes(reconstructions, image_mapping)?;
    let mut merged = MergedMeasurements::default();
    // Each kept row with the input that states its length.
    let mut kept: Vec<(usize, DistanceMeasurementRow)> = Vec::new();
    let mut by_pixels: HashMap<PixelPair, Vec<usize>> = HashMap::new();

    for (recon_idx, recon) in reconstructions.iter().enumerate() {
        let Some(distance) = &recon.image_set.measurements.distance else {
            continue;
        };
        let earlier_count = kept.len();
        let mut added = Vec::new();
        for mut row in distance.rows() {
            let mapped = row.endpoints.iter_mut().flatten().all(|endpoint| {
                match merged_images[recon_idx].get(&endpoint.image) {
                    Some(&image) => {
                        endpoint.image = image;
                        true
                    }
                    None => false,
                }
            });
            if !mapped {
                merged.unmapped += 1;
                continue;
            }
            let Some(pixels) = pixel_pair(&row) else {
                if kept[..earlier_count].iter().any(|(_, k)| *k == row) {
                    merged.repeated += 1;
                } else {
                    added.push((None, row));
                }
                continue;
            };
            let Some(earlier) = by_pixels.get(&pixels) else {
                added.push((Some(pixels), row));
                continue;
            };
            if row.distance.is_none() {
                merged.repeated += 1;
                continue;
            }
            // An earlier row that this input gave its length to states one of
            // this input's own lengths, so it is not compared.
            let others: Vec<usize> = earlier
                .iter()
                .copied()
                .filter(|&i| kept[i].0 != recon_idx)
                .collect();
            if others.is_empty() {
                added.push((Some(pixels), row));
            } else if others.iter().any(|&i| same_length(&kept[i].1, &row)) {
                merged.repeated += 1;
            } else if let Some(&i) = others.iter().find(|&&i| kept[i].1.distance.is_some()) {
                merged.conflicts.push(MeasurementConflict {
                    recon_idx,
                    left_out: row,
                    kept_recon_idx: kept[i].0,
                    kept: kept[i].1.clone(),
                });
            } else {
                let (stated_by, first) = &mut kept[others[0]];
                *stated_by = recon_idx;
                first.distance = row.distance;
                first.unit = row.unit;
                merged.repeated += 1;
            }
        }
        // Indexed only now, so that rows of one input are not compared with
        // each other.
        for (pixels, row) in added {
            if let Some(pixels) = pixels {
                by_pixels.entry(pixels).or_default().push(kept.len());
            }
            kept.push((recon_idx, row));
        }
    }

    if !kept.is_empty() {
        let rows: Vec<_> = kept.into_iter().map(|(_, row)| row).collect();
        merged.measurements.distance = Some(DistanceMeasurementsData::from_rows(&rows));
    }
    Ok(merged)
}

/// Two pixels, each an image and the bits of its coordinates, in sorted order.
type PixelPair = [(u32, [u32; 2]); 2];

/// The two pixels `row` joins, the same for either order of its endpoints, or
/// `None` when an endpoint is absent.
fn pixel_pair(row: &DistanceMeasurementRow) -> Option<PixelPair> {
    let pixel = |e: DistanceMeasurementEndpoint| (e.image, e.xy.map(f32::to_bits));
    let mut pair = [pixel(row.endpoints[0]?), pixel(row.endpoints[1]?)];
    pair.sort_unstable();
    Some(pair)
}

/// Whether both rows state a length and the two are the same
/// ([`SAME_LENGTH_RELATIVE_TOLERANCE`]).
fn same_length(a: &DistanceMeasurementRow, b: &DistanceMeasurementRow) -> bool {
    let metres =
        |row: &DistanceMeasurementRow| row.distance.map(|d| f64::from(d) * row.unit.in_metres());
    match (metres(a), metres(b)) {
        (Some(a), Some(b)) => (a - b).abs() <= SAME_LENGTH_RELATIVE_TOLERANCE * a.max(b),
        _ => false,
    }
}

#[cfg(test)]
mod tests;
