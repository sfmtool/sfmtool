// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The figures of a colour model that the Colour Model panel draws and the
//! MCP tools `get_colour_model` and `get_colour_records` report, read from the
//! stored model without opening a file. Both ask these functions, so the wire
//! and the panel give one answer.

use std::collections::BTreeMap;

use sfmtool_core::reconstruction::colour_model::{
    CameraResponse, CameraVignetting, StoredColourModel,
};
use sfmtool_core::reconstruction::image_adjustment_statistics::ComponentStatistics;
use sfmtool_core::reconstruction::view_direction_term_size_stops;
use sfmtool_core::EditedReconstruction;

use crate::histogram::Histogram;

/// The four quantities a connected set has a histogram of, as the panel names
/// them, in the order of [`ConnectedSet::histograms`]: the exposure offset,
/// then the offset of each channel.
pub(crate) const COMPONENTS: [&str; 4] = ["exposure offset", "R offset", "G offset", "B offset"];

/// One image's colour record, in stops. An image that is not calibrated has
/// no figures: every field but [`Self::calibrated`] is `None`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ImageFigures {
    /// Whether the image is calibrated.
    pub(crate) calibrated: bool,
    /// How much brighter the photograph is than the common colour space.
    pub(crate) exposure_offset: Option<f32>,
    /// The standard error of the exposure offset, `None` where it is not
    /// known.
    pub(crate) exposure_error: Option<f32>,
    /// The offset of each of R, G and B, which sum to zero.
    pub(crate) channel_offsets: Option<[f32; 3]>,
    /// The one standard error that holds for each channel offset, `None`
    /// where it is not known.
    pub(crate) channel_error: Option<f32>,
    /// The image's connected set, as the calibration numbered it.
    pub(crate) set: Option<u32>,
}

impl ImageFigures {
    pub(super) const NOT_CALIBRATED: Self = Self {
        calibrated: false,
        exposure_offset: None,
        exposure_error: None,
        channel_offsets: None,
        channel_error: None,
        set: None,
    };

    /// The value of component `component` of [`COMPONENTS`].
    pub(crate) fn component(&self, component: usize) -> Option<f32> {
        match component {
            0 => self.exposure_offset,
            c => self.channel_offsets?.get(c - 1).copied(),
        }
    }
}

/// The figures of each image of `model`, in image order.
pub(crate) fn image_figures(model: &StoredColourModel) -> Vec<ImageFigures> {
    let known = |v: f32| v.is_finite().then_some(v);
    let errors = model.image_record_standard_errors();
    let sets = model
        .calibration()
        .map_or(&[][..], |record| &record.image_connected_sets);
    model
        .model()
        .images()
        .iter()
        .enumerate()
        .map(|(i, record)| {
            if !record.calibrated {
                return ImageFigures::NOT_CALIBRATED;
            }
            let error = errors.get(i);
            ImageFigures {
                calibrated: true,
                exposure_offset: Some(record.exposure_offset),
                exposure_error: error.and_then(|e| known(e.exposure_offset_stops)),
                channel_offsets: Some(record.channel_offsets),
                channel_error: error.and_then(|e| known(e.channel_offset_stops)),
                set: sets.get(i).copied(),
            }
        })
        .collect()
}

/// One camera's two curves, as the model stores them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CameraFigures {
    pub(crate) vignetting: CameraVignetting,
    /// The response, whose `calibrated` says whether it is kept.
    pub(crate) response: CameraResponse,
}

impl CameraFigures {
    /// Whether the camera's vignetting is kept. The model stores no status for
    /// it: one that is not kept has no gain at any radius.
    pub(crate) fn vignetting_kept(&self) -> bool {
        !self.vignetting.is_zero()
    }
}

/// The curves of each camera of `model`, in camera order.
pub(crate) fn camera_figures(model: &StoredColourModel) -> Vec<CameraFigures> {
    let model = model.model();
    let curves = model.vignetting().iter().zip(model.response());
    curves
        .map(|(&vignetting, &response)| CameraFigures {
            vignetting,
            response,
        })
        .collect()
}

/// The calibrated images whose records are in one common colour space.
///
/// The exposure of an image of one set relative to an image of another is
/// unknown, so a mean, a spread or a histogram is of one set.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ConnectedSet {
    /// The set's number, as the calibration gave it.
    pub(crate) set: u32,
    /// Its images' indexes, increasing.
    pub(crate) images: Vec<usize>,
    /// The mean of its images' exposure offsets, in stops.
    pub(crate) mean_exposure: f64,
    /// The histogram of each of [`COMPONENTS`] over its images, in stops.
    pub(crate) histograms: [Histogram; COMPONENTS.len()],
}

/// The connected sets of the images `figures` describes, the one with the most
/// images first and equal ones by their numbers.
pub(crate) fn connected_sets(figures: &[ImageFigures]) -> Vec<ConnectedSet> {
    let mut members: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (i, image) in figures.iter().enumerate() {
        if let Some(set) = image.set {
            members.entry(set).or_default().push(i);
        }
    }
    let mut sets: Vec<ConnectedSet> = members
        .into_iter()
        .map(|(set, images)| {
            let mut means = [0.0; COMPONENTS.len()];
            let histograms = std::array::from_fn(|component| {
                let values: Vec<(usize, f64)> = images
                    .iter()
                    .filter_map(|&i| Some((i, f64::from(figures[i].component(component)?))))
                    .collect();
                let plain: Vec<f64> = values.iter().map(|(_, v)| *v).collect();
                let (mean, std) =
                    ComponentStatistics::of(&plain).map_or((0.0, 0.0), |s| (s.mean, s.std));
                means[component] = mean;
                Histogram::new(values, mean, [mean - 2.0 * std, mean + 2.0 * std])
            });
            ConnectedSet {
                set,
                images,
                mean_exposure: means[0],
                histograms,
            }
        })
        .collect();
    // The sort is stable, so sets of one size keep the map's order.
    sets.sort_by_key(|set| std::cmp::Reverse(set.images.len()));
    sets
}

/// What a reconstruction's points hold of the colour model: their
/// view-direction terms. A point is named by its index in the version, which
/// an edit leaves gaps in.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PointFigures {
    /// How many points have a term, one fitted at zero among them.
    pub(crate) with_term: usize,
    /// How many points have none.
    pub(crate) without_term: usize,
    /// How many of those have none because too few of their views are of
    /// calibrated images, and the fewest a point's term was fitted from;
    /// `None` where the model does not state that.
    pub(crate) too_few_views: Option<(usize, u32)>,
    /// The histogram of the terms' sizes, in stops, `None` where no point has
    /// a term.
    pub(crate) sizes: Option<Histogram>,
}

/// The figures of the points of `edited`.
pub(crate) fn point_figures(edited: &EditedReconstruction) -> PointFigures {
    let model = edited.base.image_set.colour_model_in_step();
    let images = model.model().images();
    let min_views = model
        .calibration()
        .and_then(|record| record.view_direction_term)
        .map(|term| term.min_views);
    let mut sizes = Vec::new();
    let (mut without_term, mut too_few) = (0, 0);
    for index in edited.live_indexes() {
        let Some(point) = edited.point(index) else {
            continue;
        };
        if let Some(term) = point.view_direction_term() {
            let size = view_direction_term_size_stops(term);
            sizes.push((index as usize, f64::from(size)));
            continue;
        }
        without_term += 1;
        // A point at infinity, one with no normal and one a constraint holds
        // or ranges have none whatever their views are.
        if !point.can_have_view_direction_term() {
            continue;
        }
        let calibrated = (point.observations().iter())
            .filter(|o| {
                (images.get(o.image_index as usize)).is_some_and(|record| record.calibrated)
            })
            .count();
        too_few += usize::from(min_views.is_some_and(|min| calibrated < min as usize));
    }
    let with_term = sizes.len();
    let plain: Vec<f64> = sizes.iter().map(|(_, size)| *size).collect();
    PointFigures {
        with_term,
        without_term,
        too_few_views: min_views.map(|min| (too_few, min)),
        sizes: ComponentStatistics::of(&plain).map(|s| {
            // No size is below zero, so a lower mark there would say nothing
            // and lengthen the axis.
            let low = s.mean - 2.0 * s.std;
            let low = if low < 0.0 { f64::NAN } else { low };
            Histogram::new(sizes, s.mean, [low, s.mean + 2.0 * s.std])
        }),
    }
}
