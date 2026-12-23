// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The reference-view rule over one track: the readings across its views'
//! tiles, and the view the rule picks from them.

use std::borrow::BorrowMut;

use super::agreement::{cell_agreement, finite_middle, CellAgreement};
use super::tile::ViewTile;
use super::{choose_reference_view, ReferenceChoice, ReferenceReadings, ReferenceViewOptions};
use crate::camera::sampler::{SamplerChoice, ViewRegions};
use crate::camera::PhotographReadError;
use crate::patch::cloud::OrientedPatch;
use crate::patch::member_coherence::{member_zncc_matrix, MemberCoherenceParams};
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::self_similarity::{
    zncc_self_similarity_parts, InterleavedTile, SelfSimilarityParams,
};
use crate::patch::stored_bitmap::BitmapSurface;
use crate::patch::{PatchInputError, PatchKernelError};
use crate::progress::Progress;

/// What the reference-view rule read across one track's views, and what it
/// picked ([`read_track`]).
#[derive(Debug, Clone, PartialEq)]
pub struct TrackReading {
    /// Per view: the median of its pairwise ZNCCs with the other views, from
    /// member coherence's matrix; `None` where it has none.
    pub pair_zncc: Vec<Option<f64>>,
    /// Each view's agreement with the others over the ZNCC grid's cells.
    pub cells: CellAgreement,
    /// Per view: what the rule read of it.
    pub readings: Vec<ReferenceReadings>,
    /// What the rule decided.
    pub choice: ReferenceChoice,
}

/// The self-similarity semi-axes `[major, minor]`, in grid px, of a view's
/// `R×R` tile and of each cell of its split, read with the default
/// [`SelfSimilarityParams`], so their cap is [`tile_max_radius`]
/// ([`tile_semi_axes`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileSemiAxes {
    /// The whole tile's: the rule's radius is its semi-major axis.
    pub whole: [f64; 2],
    /// Each cell's of the ZNCC grid's split, `grid[row][col]` from the
    /// top-left cell, `NaN` for a cell with no sample on the photograph: the
    /// cell check reads a cell at the cap along both axes as holding no
    /// texture ([`cell_agreement`]).
    pub grid: [[[f64; 2]; 3]; 3],
}

/// What the rule reads of one view: the coverage, clipped share and viewing
/// angle `tile` was read with, its pair ZNCC and cell deficit, and its
/// self-similarity ellipse's semi-axes `[major, minor]` in grid px, read with
/// the default [`SelfSimilarityParams`] as [`tile_semi_axes`] reads them
/// ([`TileSemiAxes::whole`]), so their cap is [`tile_max_radius`].
pub fn readings_of(
    tile: &ViewTile,
    pair_zncc: Option<f64>,
    cell_deficit: Option<f64>,
    semi_axes: Option<[f64; 2]>,
) -> ReferenceReadings {
    ReferenceReadings {
        coverage: Some(tile.coverage),
        clipped_share: tile.clipped_share,
        viewing_angle_deg: tile.viewing_angle.map(|a| a.angle_deg),
        cell_deficit,
        pair_zncc,
        semi_major: semi_axes.map(|a| a[0]),
        semi_minor: semi_axes.map(|a| a[1]),
        max_radius: semi_axes.map(|_| tile_max_radius()),
    }
}

/// The largest radius, in grid px, of the self-similarity reading
/// [`tile_semi_axes`] and the bench take of a tile: the default
/// [`SelfSimilarityParams::max_radius`], at which a semi-major axis reads
/// "this far or further".
pub fn tile_max_radius() -> f64 {
    f64::from(SelfSimilarityParams::default().max_radius)
}

/// The semi-axes `[major, minor]`, in grid px, of the self-similarity ellipse
/// of the whole of `tile` and of each cell of its split, read the overlap way
/// over its samples on the photograph with the default parameters in one
/// call ([`zncc_self_similarity_parts`]): the readings the bench takes of each
/// view's tile, whose whole one the rule reads as its radius and whose cells
/// the cell check reads for texture. The channels are read by
/// [`InterleavedTile`]'s rule. `None` for a tile under 3 a side or of a
/// channel count that rule refuses.
pub fn tile_semi_axes(tile: &ViewTile) -> Option<TileSemiAxes> {
    let resolution = tile.resolution();
    if resolution < 3 {
        return None;
    }
    let samples: Vec<f32> = tile.samples.iter().map(|&v| f32::from(v)).collect();
    let planes = InterleavedTile::new(
        &samples,
        resolution,
        resolution,
        tile.channels(),
        Some(&tile.valid),
    )
    .ok()?;
    let parts = zncc_self_similarity_parts(
        &planes.tile(),
        planes.data(),
        &SelfSimilarityParams::default(),
    )
    .expect("an InterleavedTile is well formed, and this one is square and at least 3 x 3");
    Some(TileSemiAxes {
        whole: parts.whole.ellipse.axes,
        grid: parts
            .grid
            .each_ref()
            .map(|row| row.each_ref().map(|cell| cell.ellipse.axes)),
    })
}

/// Take the readings the reference-view rule needs across a track's views and
/// run the rule ([`choose_reference_view`]).
///
/// View `v` is `members[v]`: an image of `views` and what reads its
/// photograph (a [`ViewRegions`] or a mutable reference to one). Its keypoint
/// is `keypoints[v]`; `tiles[v]` is its `R×R` tile
/// ([`render_observation_tile`](crate::patch::stored_bitmap::render_observation_tile)
/// of `patch` at that keypoint through `surface(v)`, which for no surface
/// is [`render_view_tile`](super::render_view_tile)'s tile), and
/// `semi_axes[v]` its tile's self-similarity semi-axes
/// ([`tile_semi_axes`]). A caller that rendered the tiles through the same
/// regions has member coherence's renders, which cover the same pixels, reuse
/// what the tiles read.
///
/// The pair ZNCC is the median of the view's row of member coherence's matrix
/// ([`member_zncc_matrix`]), rendered over the views' common support
/// with member coherence's window at the tiles' resolution `R` and with
/// `sampler`, anchored at each view's keypoint, and each view through its
/// surface, `surface(v)`, where it has one, so the pair term reads the same
/// surface the tiles were rendered through. `|_| None` reads every view on
/// the flat square. The cell readings are taken on
/// the tiles themselves and their cells' semi-axes ([`cell_agreement`]):
/// member coherence renders only
/// the samples inside its window's disk and common to every member, so its
/// corner cells would hold part of their square, and the cell check was
/// measured on whole cells with each pair's own support. Nothing coarser than
/// `R`, and nothing outside the tile, is read.
///
/// Two views of one image share the matrix row of the first of them, as
/// member coherence counts an image once.
///
/// The rule runs with `options`.
///
/// # Errors
///
/// [`PatchKernelError::Photograph`] with the error of a read of a view's
/// photograph that failed, and, before reading anything,
/// [`PatchKernelError::Input`] when `keypoints`, `tiles` or `semi_axes` is
/// not parallel to `members`, a tile is not square with one valid flag per
/// sample, the tiles differ in resolution or channels, or a member's image is
/// past `views`.
#[allow(clippy::too_many_arguments)]
pub fn read_track<'r, 's>(
    patch: &OrientedPatch,
    views: &[ProjectedImage<'_>],
    members: &mut [(u32, impl BorrowMut<ViewRegions<'r>>)],
    keypoints: &[Option<[f64; 2]>],
    tiles: &[&ViewTile],
    semi_axes: &[Option<TileSemiAxes>],
    surface: impl Fn(usize) -> Option<&'s BitmapSurface>,
    sampler: SamplerChoice,
    options: &ReferenceViewOptions,
    progress: &Progress<'_>,
) -> Result<TrackReading, PatchKernelError> {
    let k = members.len();
    for (argument, len) in [
        ("keypoints", keypoints.len()),
        ("tiles", tiles.len()),
        ("semi_axes", semi_axes.len()),
    ] {
        PatchInputError::check_length(len, k, || argument.into(), || "members".into())?;
    }
    PatchInputError::check_tiles(tiles, || "tiles".into())?;
    let resolution = tiles.first().map_or(2, |t| t.resolution()) as u32;
    let params = MemberCoherenceParams {
        resolution: resolution.max(2),
        sampler,
        ..MemberCoherenceParams::default()
    };
    let matrix = member_zncc_matrix(
        patch,
        views,
        members,
        Some(keypoints),
        surface,
        &params,
        progress,
    )?;
    let pair_zncc: Vec<Option<f64>> = members
        .iter()
        .map(|(image, _)| {
            let row = matrix.members.iter().position(|m| m == image)?;
            let others: Vec<f64> = (0..matrix.len())
                .filter(|&j| j != row)
                .map(|j| matrix.get(row, j))
                .collect();
            let middle = finite_middle(&others);
            middle.is_finite().then_some(middle)
        })
        .collect();
    progress.check_cancel().map_err(PhotographReadError::from)?;
    let cells = cell_agreement(tiles, semi_axes);
    let readings: Vec<ReferenceReadings> = (0..k)
        .map(|v| {
            let deficit = cells.deficit[v];
            readings_of(
                tiles[v],
                pair_zncc[v],
                deficit.is_finite().then_some(deficit),
                semi_axes[v].map(|a| a.whole),
            )
        })
        .collect();
    let choice = choose_reference_view(&readings, options);
    Ok(TrackReading {
        pair_zncc,
        cells,
        readings,
        choice,
    })
}
