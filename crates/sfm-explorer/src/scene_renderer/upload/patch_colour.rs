// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The patch atlas in the common colour space: what the HUD's *Colour
//! Correction* box draws. See `specs/gui/patch-rendering.md` § "Colour
//! Correction".
//!
//! A stored patch bitmap is a render of the point's reference photograph in
//! that photograph's own colours. With the box ticked each tile whose bitmap
//! is the render of one calibrated photograph is written to the atlas as its
//! own camera would have stored it at the common exposure and colour
//! balance: each texel decoded through the camera's response, corrected by
//! the photograph's colour record at the reference observation's keypoint
//! (`PhotographColourRecord::to_common_linear`), encoded back through the
//! same camera's response (`ResponseCurve::encode`), and rounded and clamped.
//! Every other tile is written as stored.
//!
//! The correction is made on the CPU as the tiles are written, through the
//! core functions themselves, so a texel is exactly what they give. The
//! atlas keeps the colour model it was written through
//! ([`ColouredThrough`]), and the frame compares it with the one the box
//! asks for before anything is drawn.

use std::borrow::Cow;
use std::collections::HashMap;

use rayon::prelude::*;
use sfmtool_core::reconstruction::colour_model::{
    ColourModel, PhotographColourRecord, ResponseCurve,
};
use sfmtool_core::{PointSet, SfmrReconstruction};

use crate::patch_pictures::colour::{any_image_calibrated, colour_record};

/// The colour model `recon`'s patches are drawn through, or `None` where they
/// are drawn as stored: with the box clear, and where no image of `recon` is
/// calibrated, when every tile would be written as stored.
pub(super) fn wanted_model(
    recon: &SfmrReconstruction,
    colour_correction: bool,
) -> Option<&ColourModel> {
    (colour_correction && any_image_calibrated(recon)).then(|| recon.colour_model().model())
}

/// Where one tile's correction is read from: the reference observation's
/// image, its camera and that camera's size, and the keypoint, the position on
/// the photograph the whole tile's vignetting is taken at.
#[derive(Debug, Clone, Copy, PartialEq)]
struct TileSource {
    image: u32,
    camera: u32,
    size: [u32; 2],
    keypoint: [f32; 2],
}

/// What an atlas's tiles were written through: the colour model and, per
/// slot, the tile's source, `None` for a tile written as stored. An atlas
/// written as stored throughout holds no `ColouredThrough`.
///
/// A copy of the model rather than its address or a version, as Track View's
/// mapped tiles keep theirs: the comparison is of the values a tile was
/// corrected through.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ColouredThrough {
    model: ColourModel,
    sources: Vec<Option<TileSource>>,
}

impl ColouredThrough {
    /// The colour model the tiles were corrected through.
    fn model(&self) -> &ColourModel {
        &self.model
    }
}

/// Whether an atlas written through `held` draws what `wanted` asks for, as
/// far as the model alone says: both as stored, or both through equal models.
/// The per-tile sources change only with the point set, which a new upload
/// compares in full ([`PatchColouring::is_written`]).
pub(super) fn model_is_current(
    held: Option<&ColouredThrough>,
    wanted: Option<&ColourModel>,
) -> bool {
    match (held, wanted) {
        (None, None) => true,
        (Some(held), Some(wanted)) => held.model() == wanted,
        _ => false,
    }
}

/// The source of point `point`'s tile in `point_set`, whose observations
/// name images of `recon`, or `None` where its tile is written as stored.
///
/// A tile is corrected where the point's bitmap is the render of one
/// observation, its reference observation (`reference_observations`, the rule
/// Track View reads through `crate::bench::reference_in_use`, so the two views
/// agree on which patches are one photograph's), that observation has a
/// keypoint, and its image is calibrated in `recon`'s colour model. A point
/// with no reference (`-1`: a mean of the views an older file stores, or the
/// render of an observation an edit has since removed) or no reference column
/// is written as stored.
fn tile_source(
    recon: &SfmrReconstruction,
    point_set: &PointSet,
    point: usize,
) -> Option<TileSource> {
    let reference = *point_set.reference_observations.as_ref()?.get(point)?;
    let reference = usize::try_from(reference).ok()?;
    if reference >= *point_set.observation_counts.get(point)? as usize {
        return None;
    }
    let row = point_set.observation_offsets.get(point)? + reference;
    let image = point_set.tracks.get(row)?.image_index;
    let keypoints = point_set.keypoints_xy.as_ref()?;
    if row >= keypoints.nrows() {
        return None;
    }
    if !recon
        .colour_model()
        .model()
        .images()
        .get(image as usize)?
        .calibrated
    {
        return None;
    }
    let camera = recon.image_set.images.get(image as usize)?.camera_index;
    let intrinsics = recon.image_set.cameras.get(camera as usize)?;
    Some(TileSource {
        image,
        camera,
        size: [intrinsics.width, intrinsics.height],
        keypoint: [keypoints[[row, 0]], keypoints[[row, 1]]],
    })
}

/// The tiles of one atlas in the common colour space: each slot's source, and
/// the colour record and response curve of each photograph and camera they
/// name, each made once.
pub(super) struct PatchColouring<'a> {
    model: &'a ColourModel,
    sources: Vec<Option<TileSource>>,
    records: HashMap<u32, Option<PhotographColourRecord>>,
    curves: HashMap<u32, ResponseCurve>,
}

impl<'a> PatchColouring<'a> {
    /// The colouring of the atlas packed from `packed`, points of
    /// `point_set` whose observations name images of `recon`, through
    /// `model`, `recon`'s colour model.
    pub(super) fn new(
        model: &'a ColourModel,
        recon: &SfmrReconstruction,
        point_set: &PointSet,
        packed: &[u32],
    ) -> Self {
        let mut sources: Vec<Option<TileSource>> = packed
            .iter()
            .map(|&point| tile_source(recon, point_set, point as usize))
            .collect();
        let mut records = HashMap::new();
        let mut curves = HashMap::new();
        for source in sources.iter_mut() {
            let Some(found) = *source else { continue };
            let record = *records
                .entry(found.image)
                .or_insert_with(|| colour_record(recon, found.image));
            if record.is_none() {
                // A record the model cannot make for this photograph: its
                // tile is written as stored.
                *source = None;
                continue;
            }
            curves.entry(found.camera).or_insert_with(|| {
                model
                    .response()
                    .get(found.camera as usize)
                    .copied()
                    .unwrap_or_default()
                    .curve()
            });
        }
        Self {
            model,
            sources,
            records,
            curves,
        }
    }

    /// Whether `held` is what this colouring would write: the same model and
    /// the same source for every slot.
    pub(super) fn is_written(&self, held: Option<&ColouredThrough>) -> bool {
        held.is_some_and(|held| held.model == *self.model && held.sources == self.sources)
    }

    /// What the atlas holds once this colouring is written.
    pub(super) fn coloured_through(&self) -> ColouredThrough {
        ColouredThrough {
            model: self.model.clone(),
            sources: self.sources.clone(),
        }
    }

    /// The tile of slot `slot` as the atlas holds it: `stored`, the slot's
    /// `(R, R, 4)` bitmap row-major, corrected ([`corrected_tile`]) where the
    /// slot has a source, and as stored where it has none.
    fn tile<'t>(&self, slot: usize, stored: &'t [u8]) -> Cow<'t, [u8]> {
        let Some(source) = self.sources.get(slot).copied().flatten() else {
            return Cow::Borrowed(stored);
        };
        let (Some(Some(record)), Some(curve)) = (
            self.records.get(&source.image),
            self.curves.get(&source.camera),
        ) else {
            return Cow::Borrowed(stored);
        };
        Cow::Owned(corrected_tile(stored, record, curve, source.keypoint))
    }

    /// [`Self::tile`] for every slot in `slots`, in parallel, in their order.
    pub(super) fn tiles<'t>(&self, slots: &[(usize, &'t [u8])]) -> Vec<Cow<'t, [u8]>> {
        slots
            .par_iter()
            .map(|&(slot, stored)| self.tile(slot, stored))
            .collect()
    }
}

/// `stored`, an `(R, R, 4)` RGBA patch bitmap row-major, in the common colour
/// space as its camera stores it: each texel that carries colour (alpha above
/// `0`) taken into the common colour space through `record`, the colour
/// record of its photograph, at `keypoint`
/// ([`PhotographColourRecord::to_common_linear`]), then encoded through
/// `curve`, the response of the same photograph's camera
/// ([`ResponseCurve::encode`]), and rounded and clamped to `0 ..= 255`. The
/// alpha is kept, and a texel with no colour is kept as it is.
fn corrected_tile(
    stored: &[u8],
    record: &PhotographColourRecord,
    curve: &ResponseCurve,
    keypoint: [f32; 2],
) -> Vec<u8> {
    let mut out = stored.to_vec();
    for texel in out.as_chunks_mut::<4>().0 {
        if texel[3] == 0 {
            continue;
        }
        let common = record.to_common_linear([texel[0], texel[1], texel[2]], keypoint);
        let encoded = curve.encode(common);
        for c in 0..3 {
            texel[c] = encoded[c].round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}
