// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The distance kind of the `annotations/` section of a `.sfmr` file, under
//! `annotations/distance/`: each row records a physical distance between two
//! points observed at pixel coordinates in a pair of images of the
//! reconstruction, which makes it a measurement, an annotation whose kind
//! states a quantity.
//!
//! A row may leave its stated distance or either endpoint absent, which its
//! columns store as a sentinel; [`DistanceAnnotationsData::row`] reads those as
//! `None` and [`DistanceAnnotationsData::from_rows`] writes them, so no reader
//! outside this crate tests a sentinel. A file of version 17 to 21 stores the
//! same entries under `annotations/distance/`
//! ([`DistanceNames`](crate::entries::DistanceNames)). See
//! `specs/formats/sfmr-file-format.md` § "10. Annotations (Optional, version 17+)".

use ndarray::{Array1, Array2, Array3};
use serde::{Deserialize, Serialize};

use crate::entries::DistanceNames;
use crate::label::validate_label_row;
use crate::types::{SfmrCamera, WORLD_SPACE_UNITS};

/// Physical length unit for a measurement distance — the meaning behind a
/// `annotations/distance/units` code, drawn from [`WORLD_SPACE_UNITS`].
///
/// On disk, `annotations/distance/metadata.json` carries a `unit_names` legend
/// and each `annotations/distance/units` row is a `uint8` index into *that*
/// legend. A reader
/// resolves every code through the file's legend and hands back the canonical
/// numbering this enum defines ([`LENGTH_UNIT_MM`] through [`LENGTH_UNIT_FT`]),
/// and a writer always states [`Self::NAMES`]. So in memory there is one
/// numbering, and a consumer of [`DistanceAnnotationsData::units`] reads it with this
/// enum or those constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LengthUnit {
    /// Millimetres (`"mm"`, `0.001` m).
    Millimetre = 0,
    /// Centimetres (`"cm"`, `0.01` m).
    Centimetre = 1,
    /// Metres (`"m"`, `1.0` m).
    Metre = 2,
    /// Inches (`"in"`, `0.0254` m).
    Inch = 3,
    /// Feet (`"ft"`, `0.3048` m).
    Foot = 4,
}

const _: () = assert!(LengthUnit::ALL.len() == WORLD_SPACE_UNITS.len());

impl LengthUnit {
    /// Every physical length unit this format defines, in canonical order: a
    /// unit's position here is its [`Self::code`], and this is the legend a
    /// writer states and a reader normalises onto.
    pub const ALL: [LengthUnit; 5] = [
        Self::Millimetre,
        Self::Centimetre,
        Self::Metre,
        Self::Inch,
        Self::Foot,
    ];

    /// The canonical legend, one name per entry of [`Self::ALL`], drawn from
    /// [`WORLD_SPACE_UNITS`].
    pub const NAMES: [&'static str; 5] = [
        WORLD_SPACE_UNITS[0].0,
        WORLD_SPACE_UNITS[1].0,
        WORLD_SPACE_UNITS[2].0,
        WORLD_SPACE_UNITS[3].0,
        WORLD_SPACE_UNITS[4].0,
    ];

    /// The canonical code for this unit: its index in [`Self::ALL`].
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// The legend name for this unit (the same spelling as
    /// [`WORLD_SPACE_UNITS`]).
    pub const fn name(self) -> &'static str {
        WORLD_SPACE_UNITS[self.code() as usize].0
    }

    /// The length of one unit in metres, from [`WORLD_SPACE_UNITS`].
    pub const fn in_metres(self) -> f64 {
        WORLD_SPACE_UNITS[self.code() as usize].1
    }

    /// The unit a legend name denotes, or `None` for a name this format does
    /// not define.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|u| u.name() == name)
    }

    /// The unit a canonical code denotes, or `None` for a code outside
    /// `0..Self::ALL.len()`.
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Millimetre),
            1 => Some(Self::Centimetre),
            2 => Some(Self::Metre),
            3 => Some(Self::Inch),
            4 => Some(Self::Foot),
            _ => None,
        }
    }
}

/// In-memory [`DistanceAnnotationsData::units`] code for [`LengthUnit::Millimetre`].
pub const LENGTH_UNIT_MM: u8 = LengthUnit::Millimetre.code();
/// In-memory [`DistanceAnnotationsData::units`] code for [`LengthUnit::Centimetre`].
pub const LENGTH_UNIT_CM: u8 = LengthUnit::Centimetre.code();
/// In-memory [`DistanceAnnotationsData::units`] code for [`LengthUnit::Metre`].
pub const LENGTH_UNIT_M: u8 = LengthUnit::Metre.code();
/// In-memory [`DistanceAnnotationsData::units`] code for [`LengthUnit::Inch`].
pub const LENGTH_UNIT_IN: u8 = LengthUnit::Inch.code();
/// In-memory [`DistanceAnnotationsData::units`] code for [`LengthUnit::Foot`].
pub const LENGTH_UNIT_FT: u8 = LengthUnit::Foot.code();

/// The image index an absent endpoint stores in
/// `annotations/distance/image_indexes`: `u32::MAX`, the `uint32` form of
/// `-1`. Its two coordinates in `annotations/distance/endpoints_xy` are both
/// `NaN`, as an unconstrained point stores `NaN` in
/// `points3d/constraint_distances` beside `0xFFFFFFFF` in
/// `points3d/constraint_reference_images`.
pub const ABSENT_ENDPOINT_IMAGE: u32 = u32::MAX;

/// One endpoint of a stored distance measurement as the file stores it: an
/// image of the reconstruction and the `float32` pixel in it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistanceEndpoint {
    /// The image, by its index into `images/`.
    pub image: u32,
    /// The pixel `(x, y)` in that image (top-left origin, half-pixel centres).
    pub xy: [f32; 2],
}

/// One row of [`DistanceAnnotationsData`] with its absent parts as `None`:
/// what [`DistanceAnnotationsData::row`] gives and
/// [`DistanceAnnotationsData::from_rows`] takes.
#[derive(Debug, Clone, PartialEq)]
pub struct DistanceAnnotationRow {
    /// Endpoints `0` and `1`, each `None` where it is absent.
    pub endpoints: [Option<DistanceEndpoint>; 2],
    /// The stated distance in [`Self::unit`], or `None` where the row states
    /// none.
    pub distance: Option<f32>,
    /// The unit the stated distance is in, or is given in once there is one.
    pub unit: LengthUnit,
    /// The label ([`validate_stored_label`](crate::validate_stored_label)).
    pub label: String,
}

/// Metadata from `annotations/distance/metadata.json.zst`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistanceAnnotationsMetadata {
    /// Number of distances (`>= 1`). Must match top-level
    /// `SfmrMetadata::annotation_distance_count`.
    pub annotation_distance_count: u32,
    /// The legend `annotations/distance/units` indexes, one unit name per code in code
    /// order. A writer always writes [`LengthUnit::NAMES`]; a reader accepts
    /// any non-empty list of unique defined unit names in any order and
    /// normalises the column onto the canonical order.
    pub unit_names: Vec<String>,
}

/// Physical distances, the distance kind of the `.sfmr` `annotations/`
/// section, stored under `annotations/distance/`.
///
/// Each row records a physical distance between two points observed in
/// images of the reconstruction. Absent (`None` on
/// [`AnnotationsData::distance`](crate::AnnotationsData::distance)) when the reconstruction has no
/// distances; when present, there is at least one (`len() >= 1`).
///
/// The columns are flat arrays in the shapes the file stores, as every other
/// column of the format is, and the Python binding hands them over as arrays.
/// A row's stated distance and each of its endpoints may be absent, stored as a
/// sentinel: `NaN` in [`Self::distances`], and [`ABSENT_ENDPOINT_IMAGE`] with
/// `(NaN, NaN)` for an endpoint. [`Self::row`], [`Self::stated_distance`] and
/// [`Self::endpoint`] read them as `None`, and [`Self::from_rows`] writes them,
/// so a reader of the rows works with `Option`s. Equality treats two `NaN`s
/// as equal, since both say the same thing is absent.
///
/// Both distances and endpoint pixel coordinates are stored as `float32`.
/// Physical distance measurements (tape measures, laser rangefinders,
/// calibrated scale bars) carry at most four to five significant digits, and
/// `float32`'s 24-bit significand (relative rounding error at most `2^-24`,
/// roughly seven decimal digits) preserves them across positive lengths from
/// micrometres to kilometres at half the storage of `float64`. Endpoint pixel
/// coordinates use `float32` for the same reason `tracks/keypoints_xy` does:
/// sub-pixel image coordinates up to tens of thousands of pixels need far fewer
/// than seven digits.
#[derive(Debug, Clone)]
pub struct DistanceAnnotationsData {
    /// `(N,)` stated physical distance per measurement, strictly positive and
    /// finite, in the unit named by the matching row of [`Self::units`], or
    /// `NaN` for a measurement that states none.
    ///
    /// On disk `annotations/distance/distances.{N}.float32.zst`.
    pub distances: Array1<f32>,
    /// `(N,)` physical length unit code per measurement in the canonical
    /// numbering of [`LengthUnit`] ([`LENGTH_UNIT_MM`] through
    /// [`LENGTH_UNIT_FT`]). A row that states no distance still carries a
    /// unit: the one its distance is given in once it is given.
    ///
    /// On disk `annotations/distance/units.{N}.uint8.zst`, indexing the
    /// `unit_names` legend in `annotations/distance/metadata.json.zst`. The reader resolves every
    /// code through the file's legend and normalises onto the canonical
    /// numbering at the I/O boundary; the writer always states
    /// [`LengthUnit::NAMES`].
    pub units: Array1<u8>,
    /// `(N, 2)` image index pair `[img_0, img_1]` into `images/`, each below
    /// `image_count`, or [`ABSENT_ENDPOINT_IMAGE`] for an absent endpoint.
    /// Both endpoints may lie in the same image (`img_0 == img_1`).
    ///
    /// On disk `annotations/distance/image_indexes.{N}.2.uint32.zst`.
    pub image_indexes: Array2<u32>,
    /// `(N, 2, 2)` sub-pixel endpoint coordinates where `[i, k, 0..2]` is
    /// `(x, y)` in pixel coordinates of `images[image_indexes[[i, k]]]` for
    /// endpoint `k` in `{0, 1}` (top-left origin, half-pixel centres, finite
    /// and within `[0, width) × [0, height)` of that image's camera), or
    /// `(NaN, NaN)` for an absent endpoint.
    ///
    /// On disk `annotations/distance/endpoints_xy.{N}.2.2.float32.zst`.
    pub endpoints_xy: Array3<f32>,
    /// `N` human-readable labels or descriptions, one per measurement, each
    /// valid by [`validate_stored_label`](crate::validate_stored_label).
    ///
    /// On disk `annotations/distance/labels.json.zst`.
    pub labels: Vec<String>,
}

impl PartialEq for DistanceAnnotationsData {
    fn eq(&self, other: &Self) -> bool {
        let same = |a: &f32, b: &f32| a == b || (a.is_nan() && b.is_nan());
        self.distances.shape() == other.distances.shape()
            && self
                .distances
                .iter()
                .zip(&other.distances)
                .all(|(a, b)| same(a, b))
            && self.units == other.units
            && self.image_indexes == other.image_indexes
            && self.endpoints_xy.shape() == other.endpoints_xy.shape()
            && self
                .endpoints_xy
                .iter()
                .zip(&other.endpoints_xy)
                .all(|(a, b)| same(a, b))
            && self.labels == other.labels
    }
}

impl DistanceAnnotationsData {
    /// Number of distances.
    pub fn len(&self) -> usize {
        self.distances.len()
    }

    /// Whether this struct holds zero distances (which is invalid on disk;
    /// leave [`AnnotationsData::distance`](crate::AnnotationsData::distance) `None` instead).
    pub fn is_empty(&self) -> bool {
        self.distances.is_empty()
    }

    /// Row `i`'s stated distance, or `None` where it states none (`NaN`) or
    /// there is no row `i`.
    pub fn stated_distance(&self, i: usize) -> Option<f32> {
        self.distances.get(i).copied().filter(|d| !d.is_nan())
    }

    /// Endpoint `k` (`0` or `1`) of row `i`, or `None` where it is absent
    /// ([`ABSENT_ENDPOINT_IMAGE`]) or there is no such entry.
    ///
    /// Read through `.get`, so a value built by hand whose columns disagree in
    /// length reads a missing image index as an absent endpoint and a missing
    /// coordinate as not a number, never as a panic. A load refuses such a
    /// value, so an endpoint read from a file is read exactly.
    pub fn endpoint(&self, i: usize, k: usize) -> Option<DistanceEndpoint> {
        let image = self.image_indexes.get((i, k)).copied()?;
        if image == ABSENT_ENDPOINT_IMAGE {
            return None;
        }
        let xy = [0, 1].map(|c| {
            self.endpoints_xy
                .get((i, k, c))
                .copied()
                .unwrap_or(f32::NAN)
        });
        Some(DistanceEndpoint { image, xy })
    }

    /// Row `i`, with its absent stated distance and endpoints read as `None`.
    ///
    /// Read through `.get`, as [`Self::endpoint`] is: in a value built by hand
    /// whose columns disagree in length, a missing distance reads as none, a
    /// missing unit code or one that names no unit as metres, and a missing
    /// label as empty.
    pub fn row(&self, i: usize) -> DistanceAnnotationRow {
        DistanceAnnotationRow {
            endpoints: [self.endpoint(i, 0), self.endpoint(i, 1)],
            distance: self.stated_distance(i),
            unit: self
                .units
                .get(i)
                .and_then(|&code| LengthUnit::from_code(code))
                .unwrap_or(LengthUnit::Metre),
            label: self.labels.get(i).cloned().unwrap_or_default(),
        }
    }

    /// Every row, in stored order ([`Self::row`]).
    pub fn rows(&self) -> Vec<DistanceAnnotationRow> {
        (0..self.len()).map(|i| self.row(i)).collect()
    }

    /// The columns that hold `rows`, each `None` written as its sentinel.
    ///
    /// A file holds at least one row, so for an empty `rows` this gives
    /// columns [`validate_distance_annotations`] refuses; leave
    /// [`AnnotationsData::distance`](crate::AnnotationsData::distance) `None` instead.
    pub fn from_rows(rows: &[DistanceAnnotationRow]) -> Self {
        let n = rows.len();
        let endpoint = |i: usize, k: usize| rows[i].endpoints[k];
        Self {
            distances: Array1::from_iter(rows.iter().map(|r| r.distance.unwrap_or(f32::NAN))),
            units: Array1::from_iter(rows.iter().map(|r| r.unit.code())),
            image_indexes: Array2::from_shape_fn((n, 2), |(i, k)| {
                endpoint(i, k).map_or(ABSENT_ENDPOINT_IMAGE, |e| e.image)
            }),
            endpoints_xy: Array3::from_shape_fn((n, 2, 2), |(i, k, c)| {
                endpoint(i, k).map_or(f32::NAN, |e| e.xy[c])
            }),
            labels: rows.iter().map(|r| r.label.clone()).collect(),
        }
    }
}

/// The unit each legend name denotes, in the order given — the legend a stored
/// `annotations/distance/units` code indexes.
///
/// A legend must name at least one unit, name only units in
/// [`LengthUnit::NAMES`], and name each at most once. Read and verify both
/// resolve stored codes through a legend this accepted, so a file states its
/// own numbering and a reader normalises it onto the canonical order at the
/// I/O boundary.
pub(crate) fn parse_unit_names<S: AsRef<str>>(names: &[S]) -> Result<Vec<LengthUnit>, String> {
    if names.is_empty() {
        return Err("unit_names is empty, so it names no unit at all".into());
    }
    let mut legend = Vec::with_capacity(names.len());
    for (i, name) in names.iter().enumerate() {
        let name = name.as_ref();
        let unit = LengthUnit::from_name(name).ok_or_else(|| {
            format!(
                "unit_names[{i}] is {name:?}, not one of {:?}",
                LengthUnit::NAMES
            )
        })?;
        if legend.contains(&unit) {
            return Err(format!(
                "unit_names[{i}] repeats {name:?}, which already has a code"
            ));
        }
        legend.push(unit);
    }
    Ok(legend)
}

/// Read and validate the `unit_names` legend from the distance kind's
/// `metadata.json`, which `names` names in a refusal.
pub(crate) fn read_distance_unit_legend(
    distance_meta: &serde_json::Value,
    names: DistanceNames,
) -> Result<Vec<LengthUnit>, String> {
    let prefix = names.prefix;
    let value = distance_meta.get("unit_names").ok_or_else(|| {
        format!("{prefix}metadata.json carries no unit_names to read the unit codes through")
    })?;
    let names: Vec<String> = value
        .as_array()
        .and_then(|items| {
            items
                .iter()
                .map(|v| Some(v.as_str()?.to_string()))
                .collect::<Option<Vec<String>>>()
        })
        .ok_or_else(|| {
            format!("{prefix}metadata.json's unit_names is {value}, not a list of names")
        })?;
    parse_unit_names(&names)
}

/// Resolve each code of the distance kind's `units` entry through `legend`.
///
/// A code past the legend's end is rejected rather than guessed at. Both the
/// reader and the verifier pass the file's legend.
pub(crate) fn resolve_distance_units(
    codes: &[u8],
    legend: &[LengthUnit],
    names: DistanceNames,
) -> Result<Vec<LengthUnit>, String> {
    codes
        .iter()
        .enumerate()
        .map(|(i, &code)| {
            legend.get(code as usize).copied().ok_or_else(|| {
                format!(
                    "{}units row {i} is {code}, past the {} names its legend gives",
                    names.prefix,
                    legend.len()
                )
            })
        })
        .collect()
}

/// Validate a [`DistanceAnnotationsData`] against the reconstruction's images
/// and cameras.
///
/// Checks that `distances` has at least one row (`>= 1` and fits in `u32`),
/// all five columns agree in shape, every distance is NaN (none stated) or
/// finite and strictly positive, every unit code is a canonical
/// [`LengthUnit`] code (`0..=4`), every label is valid
/// ([`validate_stored_label`](crate::validate_stored_label)), and every endpoint is either absent,
/// [`ABSENT_ENDPOINT_IMAGE`] with both coordinates `NaN`, or present, an image
/// index below `camera_indexes.len()` with a valid camera index and an
/// `(x, y)` that is finite and within `[0, width) × [0, height)` of its
/// image's camera. The index is [`ABSENT_ENDPOINT_IMAGE`] if and only if both
/// coordinates are `NaN`: a `NaN` in one coordinate only, `NaN` coordinates
/// with a present index, and that index with a coordinate that is not `NaN`
/// are each refused.
///
/// Read, write and verify all route through this so the three enforce the same
/// rules.
pub fn validate_distance_annotations(
    distances: &DistanceAnnotationsData,
    camera_indexes: &[u32],
    cameras: &[SfmrCamera],
) -> Result<(), String> {
    validate_distances_of_file(distances, camera_indexes, cameras, DistanceNames::CURRENT)
}

/// [`validate_distance_annotations`] for the columns of a file that stores
/// them under `names`, so that a refusal names the entries the file holds.
pub(crate) fn validate_distances_of_file(
    measurements: &DistanceAnnotationsData,
    camera_indexes: &[u32],
    cameras: &[SfmrCamera],
    names: DistanceNames,
) -> Result<(), String> {
    let DistanceNames { prefix, count_key } = names;
    let n = measurements.distances.len();
    if n == 0 {
        return Err(
            "the distance kind must have at least one distance (leave it None when there are none)"
                .into(),
        );
    }
    if u32::try_from(n).is_err() {
        return Err(format!(
            "annotation distance count {n} exceeds u32::MAX ({})",
            u32::MAX
        ));
    }
    if measurements.units.len() != n {
        return Err(format!(
            "{prefix}units len {} != {count_key} {n}",
            measurements.units.len()
        ));
    }
    if measurements.image_indexes.shape() != [n, 2] {
        return Err(format!(
            "{prefix}image_indexes shape {:?} != [{n}, 2]",
            measurements.image_indexes.shape()
        ));
    }
    if measurements.endpoints_xy.shape() != [n, 2, 2] {
        return Err(format!(
            "{prefix}endpoints_xy shape {:?} != [{n}, 2, 2]",
            measurements.endpoints_xy.shape()
        ));
    }
    if measurements.labels.len() != n {
        return Err(format!(
            "{prefix}labels len {} != {count_key} {n}",
            measurements.labels.len()
        ));
    }

    let image_count = camera_indexes.len();
    let labels_entry = format!("{prefix}labels");
    for i in 0..n {
        let d = measurements.distances[i];
        if !d.is_nan() && !(d.is_finite() && d > 0.0) {
            return Err(format!(
                "{prefix}distances row {i} is {d}, which must be finite and \
                 strictly positive, or NaN for no stated distance"
            ));
        }
        let code = measurements.units[i];
        if LengthUnit::from_code(code).is_none() {
            return Err(format!(
                "{prefix}units row {i} is {code}, past the {} names its legend gives",
                LengthUnit::ALL.len()
            ));
        }
        validate_label_row(&labels_entry, i, &measurements.labels[i])?;
        for k in 0..2 {
            let x = measurements.endpoints_xy[[i, k, 0]];
            let y = measurements.endpoints_xy[[i, k, 1]];
            let absent_xy = x.is_nan() && y.is_nan();
            let image = measurements.image_indexes[[i, k]];
            if image == ABSENT_ENDPOINT_IMAGE {
                if !absent_xy {
                    return Err(format!(
                        "{prefix}endpoints_xy[{i}, {k}] is ({x}, {y}), but \
                         image_indexes[{i}, {k}] is {ABSENT_ENDPOINT_IMAGE}, an absent endpoint, \
                         whose coordinates must both be NaN"
                    ));
                }
                continue;
            }
            if absent_xy {
                return Err(format!(
                    "{prefix}endpoints_xy[{i}, {k}] is ({x}, {y}), an absent \
                     endpoint, but image_indexes[{i}, {k}] is {image}, not \
                     {ABSENT_ENDPOINT_IMAGE}"
                ));
            }
            let img = image as usize;
            let cam = *camera_indexes.get(img).ok_or_else(|| {
                format!(
                    "{prefix}image_indexes[{i}, {k}] = {img} is out of range for \
                     {image_count} images"
                )
            })? as usize;
            let c = cameras.get(cam).ok_or_else(|| {
                format!("{prefix}image_indexes[{i}, {k}] = {img}: camera index {cam} out of range")
            })?;
            if !x.is_finite() || !y.is_finite() {
                return Err(format!(
                    "{prefix}endpoints_xy[{i}, {k}] is not finite: ({x}, {y})"
                ));
            }
            if !(x >= 0.0 && x < c.width as f32 && y >= 0.0 && y < c.height as f32) {
                return Err(format!(
                    "{prefix}endpoints_xy[{i}, {k}] = ({x}, {y}) is outside image bounds \
                     [0, {}) x [0, {})",
                    c.width, c.height
                ));
            }
        }
    }
    Ok(())
}
