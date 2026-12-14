// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The colour model stored in the `colour_model/` section of a `.sfmr` file:
//! per image an exposure offset, three channel offsets, a status and the
//! standard error of the record, per camera a vignetting curve per channel
//! and its covered radius, and a metadata object that states the model, the
//! calibration that fitted it and how the file's other contents treat it.
//!
//! The section is in every file from [`crate::COLOUR_MODEL_FORMAT_VERSION`]
//! on. A file with no fitted model holds the identity model, every image not
//! calibrated, which is also what a file of an older version reads as. See
//! `specs/formats/sfmr-file-format.md` § "11. Colour model (version 19+)".

use ndarray::{Array1, Array2, Array3};
use serde_json::{json, Map, Value};

use crate::observation_readings::ReadingSampler;

/// How far the three channel offsets of one image may sum from zero, in
/// stops: `float32` rounding of three offsets of a few stops is under
/// `1e-6`, so a sum past this is a set of offsets that was never centred.
pub const COLOUR_CHANNEL_OFFSET_SUM_TOLERANCE: f32 = 1e-4;

/// The one `NaN` a file stores, bits `0x7FC00000`: a quiet `NaN` with a
/// positive sign and no payload. Written as its bits, since the language
/// fixes neither the sign nor the payload of [`f32::NAN`].
pub const COLOUR_MODEL_NAN: f32 = f32::from_bits(0x7FC0_0000);

/// `colour_model/metadata.json`'s `model.decode`: how a stored value becomes
/// linear light.
pub const COLOUR_MODEL_DECODE: &str =
    "L = v / 12.92 where v <= 0.04045, else ((v + 0.055) / 1.055)^2.4, with v = S / 255 and S \
     the stored 8-bit value, per channel";
/// `colour_model/metadata.json`'s `model.apply`: how a linear value is mapped
/// into the common colour space.
pub const COLOUR_MODEL_APPLY: &str =
    "L_common = L / 2^(exposure_offset + channel_offset + log2_vignetting), per channel, with \
     the exposure_offset and channel_offset of the pixel's image and the log2_vignetting of \
     that image's camera at the pixel";
/// `colour_model/metadata.json`'s `model.stages[0].definition`.
pub const COLOUR_MODEL_EXPOSURE: &str =
    "exposure_offset: stops by which the image is brighter than the common colour space";
/// `colour_model/metadata.json`'s `model.stages[1].definition`.
pub const COLOUR_MODEL_CHANNEL_OFFSETS: &str =
    "channel_offset per R, G, B, in stops, summing to 0 over the three channels";
/// `colour_model/metadata.json`'s `model.stages[2].definition`.
pub const COLOUR_MODEL_VIGNETTING: &str =
    "log2_vignetting = a1*p^2 + a2*p^4 + a3*p^6 per channel, p = min(r, covered_radius), r the \
     distance of the pixel position from the image centre (width / 2, height / 2) divided by \
     the centre-to-corner distance, the centre of the pixel at column x and row y at \
     (x + 0.5, y + 0.5), covered_radius per camera";
/// `colour_model/metadata.json`'s `model.recentring`.
pub const COLOUR_MODEL_RECENTRING: &str =
    "a joint calibration leaves the mean exposure_offset 0 and the mean channel_offset 0 per \
     channel over the calibrated images of each connected set; a later change that calibrates, \
     adds or removes images changes no other record, so the means over the calibrated images \
     of a file need not be 0";
/// `colour_model/metadata.json`'s `model.clipped`.
pub const COLOUR_MODEL_CLIPPED: &str =
    "a calibration leaves out of its fit every sample with a photograph pixel of 0 or 255 in \
     any channel under the sample's footprint";

/// The four kinds of content `colour_model/metadata.json`'s `applied_to`
/// names, in the order a writer states them. Each is `false` in a file of
/// [`crate::COLOUR_MODEL_FORMAT_VERSION`]: nothing in the file is computed
/// through the colour model.
pub const COLOUR_MODEL_APPLIED_TO_NAMES: [&str; 4] = [
    "patch_bitmaps",
    "observation_readings",
    "visibility_bits",
    "keypoints",
];

/// Whether an image's record was fitted: the meaning behind a
/// `colour_model/image_status` code.
///
/// The stored column is numeric and a file reads its codes through the
/// `image_status_names` legend of `colour_model/metadata.json`: a stored code
/// is an index into that list. A reader resolves every code through it and
/// hands back the canonical numbering this enum defines, and a writer states
/// the canonical legend ([`Self::NAMES`]), so in memory there is one
/// numbering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ColourImageStatus {
    /// The image has no fitted record: its exposure offset and channel
    /// offsets are `0` and its standard errors `NaN`.
    NotCalibrated = 0,
    /// The image's record was fitted.
    Calibrated = 1,
}

impl ColourImageStatus {
    /// Every status this format defines, in canonical order: a status's
    /// position here is its [`Self::code`].
    pub const ALL: [ColourImageStatus; 2] = [Self::NotCalibrated, Self::Calibrated];

    /// The canonical legend, one name per entry of [`Self::ALL`].
    pub const NAMES: [&'static str; 2] = ["not_calibrated", "calibrated"];

    /// The canonical code: `0` for [`Self::NotCalibrated`], `1` for
    /// [`Self::Calibrated`].
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// The legend name for this status.
    pub const fn name(self) -> &'static str {
        Self::NAMES[self.code() as usize]
    }

    /// The status a legend name denotes, or `None` for a name this format
    /// does not define.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.name() == name)
    }

    /// The status a canonical code stands for, or `None` for a code the
    /// format does not define.
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::NotCalibrated),
            1 => Some(Self::Calibrated),
            _ => None,
        }
    }
}

/// The settings of the joint calibration a file's colour model records, the
/// `calibration.options` object of `colour_model/metadata.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StoredColourCalibrationOptions {
    /// The fewest views a point needed to be used. At least 2.
    pub min_observations: u32,
    /// The fewest texels a point needed that every one of its views saw and
    /// none clipped. At least 1.
    pub min_texels: u32,
    /// The share of a tile's texels a view's gain was fitted on, in
    /// `(0, 1]`.
    pub trim_share: f32,
    /// The most rounds a fit ran. At least 1.
    pub max_rounds: u32,
    /// The change in stops under which a fit stopped. Finite and not
    /// negative.
    pub tolerance_stops: f32,
    /// The sampler the tiles were rendered with.
    pub sampler: ReadingSampler,
    /// The sampler rule's threshold; `Some` exactly for
    /// [`ReadingSampler::PerView`], and then finite.
    pub anisotropic_threshold: Option<f64>,
}

/// What the last joint calibration of a file's colour model measured: the
/// `calibration` object of `colour_model/metadata.json` in the state
/// `calibrated`.
///
/// The counts, the held-out leftover and the options are those of that
/// calibration as it ran. They are not updated when images are added,
/// removed or calibrated on their own afterwards, so the counts can exceed
/// what the file holds.
#[derive(Debug, Clone, PartialEq)]
pub struct ColourCalibrationRecord {
    /// Per image, its connected set: two images with the same number have
    /// records in one common colour space, and the exposure of an image of
    /// one set relative to an image of another is unknown. Any numbering
    /// does. The entry of an image that is not calibrated says nothing about
    /// its record, since it has none.
    pub image_connected_sets: Vec<u32>,
    /// The points the calibration used.
    pub point_count: u64,
    /// The observations of those points it used.
    pub observation_count: u64,
    /// The held-out leftover per channel, in stops. Finite and not negative.
    pub held_out_leftover_stops_rgb: [f32; 3],
    /// The part of the held-out leftover common to the three channels.
    pub held_out_leftover_common_stops: f32,
    /// The chromatic part of the held-out leftover.
    pub held_out_leftover_chromatic_stops: f32,
    /// The settings the calibration ran with.
    pub options: StoredColourCalibrationOptions,
}

/// The colour model of a `.sfmr` file: the six columns of its
/// `colour_model/` section and the calibration its metadata records.
///
/// `N` is the image count and `C` the camera count. Equality compares the
/// standard errors with two `NaN`s equal, since both say the same thing is
/// not known.
#[derive(Debug, Clone)]
pub struct ColourModelColumns {
    /// `(N,)` exposure offset per image, in stops. Finite; `0` for an image
    /// that is not calibrated.
    ///
    /// On disk `colour_model/image_exposure_offsets.{N}.float32.zst`.
    pub image_exposure_offsets: Array1<f32>,
    /// `(N, 3)` channel offsets per image for R, G and B, in stops. Finite,
    /// each row summing to `0` within
    /// [`COLOUR_CHANNEL_OFFSET_SUM_TOLERANCE`]; `0` for an image that is not
    /// calibrated.
    ///
    /// On disk `colour_model/image_channel_offsets_rgb.{N}.3.float32.zst`.
    pub image_channel_offsets_rgb: Array2<f32>,
    /// `(N,)` status per image in the canonical numbering of
    /// [`ColourImageStatus`].
    ///
    /// On disk `colour_model/image_status.{N}.uint8.zst`, indexing the
    /// `image_status_names` legend of `colour_model/metadata.json`.
    pub image_status: Array1<u8>,
    /// `(N, 3)` standard error of each image's record per channel, in stops:
    /// a row is three finite values that are not negative, or three `NaN`
    /// where the standard error is not known. The row of an image that is
    /// not calibrated is `NaN`.
    ///
    /// On disk
    /// `colour_model/image_record_standard_errors_rgb.{N}.3.float32.zst`.
    pub image_record_standard_errors_rgb: Array2<f32>,
    /// `(C, 3, 3)` vignetting coefficients per camera: `[c, ch, k]` is
    /// coefficient `a_(k+1)` of channel `ch` (R, G, B) of camera `c`. Finite.
    ///
    /// On disk `colour_model/camera_vignetting_rgb_r2_r4_r6.{C}.3.3.float32.zst`.
    pub camera_vignetting_rgb_r2_r4_r6: Array3<f32>,
    /// `(C,)` covered radius per camera, in units of the centre-to-corner
    /// distance. Finite and not negative; `0` for a camera with no curve.
    ///
    /// On disk `colour_model/camera_vignetting_covered_radii.{C}.float32.zst`.
    pub camera_vignetting_covered_radii: Array1<f32>,
    /// What the last joint calibration measured: `Some` exactly when at
    /// least one image is calibrated, which is the metadata's calibration
    /// state `calibrated`.
    pub calibration: Option<ColourCalibrationRecord>,
}

impl PartialEq for ColourModelColumns {
    fn eq(&self, other: &Self) -> bool {
        let errors = |c: &Self| -> Vec<u32> {
            c.image_record_standard_errors_rgb
                .iter()
                .map(|e| if e.is_nan() { u32::MAX } else { e.to_bits() })
                .collect()
        };
        self.image_exposure_offsets == other.image_exposure_offsets
            && self.image_channel_offsets_rgb == other.image_channel_offsets_rgb
            && self.image_status == other.image_status
            && self.image_record_standard_errors_rgb.shape()
                == other.image_record_standard_errors_rgb.shape()
            && errors(self) == errors(other)
            && self.camera_vignetting_rgb_r2_r4_r6 == other.camera_vignetting_rgb_r2_r4_r6
            && self.camera_vignetting_covered_radii == other.camera_vignetting_covered_radii
            && self.calibration == other.calibration
    }
}

impl ColourModelColumns {
    /// The identity model of `image_count` images and `camera_count`
    /// cameras: every image not calibrated, no camera with a curve, and no
    /// calibration. It is what a file with no fitted model holds.
    pub fn identity(image_count: usize, camera_count: usize) -> Self {
        Self {
            image_exposure_offsets: Array1::zeros(image_count),
            image_channel_offsets_rgb: Array2::zeros((image_count, 3)),
            image_status: Array1::from_elem(image_count, ColourImageStatus::NotCalibrated.code()),
            image_record_standard_errors_rgb: Array2::from_elem((image_count, 3), f32::NAN),
            camera_vignetting_rgb_r2_r4_r6: Array3::zeros((camera_count, 3, 3)),
            camera_vignetting_covered_radii: Array1::zeros(camera_count),
            calibration: None,
        }
    }

    /// Bring every value to the one spelling a file stores
    /// ([`validate_colour_model`] refuses any other): each `-0` becomes `+0`
    /// and each `NaN` the one bit pattern [`COLOUR_MODEL_NAN`], `0x7FC00000`.
    /// The values are the same numbers after it; only their bits change, so
    /// that two models that say the same thing are written as the same
    /// bytes and hash the same. The writer calls it on the value it is
    /// handed.
    pub fn canonicalize(&mut self) {
        // `-0 + 0` is `+0`, and every other number is itself.
        let number = |v: &mut f32| *v += 0.0;
        self.image_exposure_offsets.iter_mut().for_each(number);
        self.image_channel_offsets_rgb.iter_mut().for_each(number);
        self.camera_vignetting_rgb_r2_r4_r6
            .iter_mut()
            .for_each(number);
        self.camera_vignetting_covered_radii
            .iter_mut()
            .for_each(number);
        for error in self.image_record_standard_errors_rgb.iter_mut() {
            *error = if error.is_nan() {
                COLOUR_MODEL_NAN
            } else {
                *error + 0.0
            };
        }
        if let Some(record) = &mut self.calibration {
            record
                .held_out_leftover_stops_rgb
                .iter_mut()
                .for_each(number);
            number(&mut record.held_out_leftover_common_stops);
            number(&mut record.held_out_leftover_chromatic_stops);
            number(&mut record.options.tolerance_stops);
            if let Some(threshold) = &mut record.options.anisotropic_threshold {
                *threshold += 0.0;
            }
        }
    }

    /// Whether these columns hold an identity model of some image count and
    /// some camera count: each column of its shape for those counts, no
    /// image calibrated, every exposure offset, channel offset, coefficient
    /// and covered radius `0`, every standard error `NaN` and no
    /// calibration. Identity models of different image and camera counts
    /// say the same thing, that nothing was fitted.
    pub fn is_identity(&self) -> bool {
        let n = self.image_exposure_offsets.len();
        let c = self.camera_vignetting_covered_radii.len();
        self.image_channel_offsets_rgb.shape() == [n, 3]
            && self.image_status.len() == n
            && self.image_record_standard_errors_rgb.shape() == [n, 3]
            && self.camera_vignetting_rgb_r2_r4_r6.shape() == [c, 3, 3]
            && self.calibration.is_none()
            && self
                .image_status
                .iter()
                .all(|&status| status == ColourImageStatus::NotCalibrated.code())
            && self.image_exposure_offsets.iter().all(|&v| v == 0.0)
            && self.image_channel_offsets_rgb.iter().all(|&v| v == 0.0)
            && self
                .image_record_standard_errors_rgb
                .iter()
                .all(|e| e.is_nan())
            && self
                .camera_vignetting_rgb_r2_r4_r6
                .iter()
                .all(|&v| v == 0.0)
            && self
                .camera_vignetting_covered_radii
                .iter()
                .all(|&v| v == 0.0)
    }

    /// The `colour_model/metadata.json` object of these columns, for a file
    /// of `image_count` images and `camera_count` cameras.
    pub(crate) fn metadata_json(&self, image_count: usize, camera_count: usize) -> Value {
        let calibration = match &self.calibration {
            None => json!({ "state": ColourImageStatus::NotCalibrated.name() }),
            Some(record) => json!({
                "state": ColourImageStatus::Calibrated.name(),
                "point_count": record.point_count,
                "observation_count": record.observation_count,
                "image_connected_sets": record.image_connected_sets,
                "held_out_leftover_stops_rgb": record.held_out_leftover_stops_rgb,
                "held_out_leftover_common_stops": record.held_out_leftover_common_stops,
                "held_out_leftover_chromatic_stops": record.held_out_leftover_chromatic_stops,
                "options": {
                    "min_observations": record.options.min_observations,
                    "min_texels": record.options.min_texels,
                    "trim_share": record.options.trim_share,
                    "max_rounds": record.options.max_rounds,
                    "tolerance_stops": record.options.tolerance_stops,
                    "sampler": record.options.sampler,
                    "anisotropic_threshold": record.options.anisotropic_threshold,
                },
            }),
        };
        json!({
            "image_count": image_count,
            "camera_count": camera_count,
            "model": colour_model_definition(),
            "image_status_names": ColourImageStatus::NAMES,
            "calibration": calibration,
            "applied_to": applied_to(),
        })
    }
}

/// The `model` object `colour_model/metadata.json` holds, exactly: the
/// definition of the model, so that a reader with the file alone can apply
/// it. It is checked documentation, not a parameter.
pub(crate) fn colour_model_definition() -> Value {
    json!({
        "decode": COLOUR_MODEL_DECODE,
        "apply": COLOUR_MODEL_APPLY,
        "stages": [
            { "name": "exposure", "scope": "image", "definition": COLOUR_MODEL_EXPOSURE },
            {
                "name": "channel_offsets",
                "scope": "image",
                "definition": COLOUR_MODEL_CHANNEL_OFFSETS,
            },
            { "name": "vignetting", "scope": "camera", "definition": COLOUR_MODEL_VIGNETTING },
        ],
        "recentring": COLOUR_MODEL_RECENTRING,
        "clipped": COLOUR_MODEL_CLIPPED,
    })
}

/// The `applied_to` object `colour_model/metadata.json` holds, exactly: every
/// flag `false`.
pub(crate) fn applied_to() -> Value {
    Value::Object(
        COLOUR_MODEL_APPLIED_TO_NAMES
            .iter()
            .map(|name| (name.to_string(), Value::Bool(false)))
            .collect(),
    )
}

const SECTION: &str = "colour_model/metadata.json";

/// `value` as an object with exactly the keys `keys`, or why it is not one.
fn exact_object<'a>(
    what: &str,
    value: &'a Value,
    keys: &[&str],
) -> Result<&'a Map<String, Value>, String> {
    let object = value
        .as_object()
        .ok_or_else(|| format!("{what} is {value}, not an object"))?;
    if let Some(extra) = object.keys().find(|k| !keys.contains(&k.as_str())) {
        return Err(format!(
            "{what} has the key {extra}, which the format does not define"
        ));
    }
    if let Some(missing) = keys.iter().find(|k| !object.contains_key(**k)) {
        return Err(format!("{what} has no {missing}"));
    }
    Ok(object)
}

/// `object[key]` as a `u64` no larger than `max`.
fn count(what: &str, object: &Map<String, Value>, key: &str, max: u64) -> Result<u64, String> {
    object[key].as_u64().filter(|&v| v <= max).ok_or_else(|| {
        format!(
            "{what}'s {key} is {}, not a whole number from 0 to {max}",
            object[key]
        )
    })
}

/// `value` as a `float32`: a JSON number, read as the nearest `float32`.
fn float(what: &str, value: &Value) -> Result<f32, String> {
    value
        .as_f64()
        .map(|v| v as f32)
        .ok_or_else(|| format!("{what} is {value}, not a number"))
}

/// The status each legend name denotes, in the order given: the legend a
/// stored `image_status` code indexes. A legend names at least one status,
/// only statuses this format defines, and each of them once.
fn parse_image_status_names(value: &Value) -> Result<Vec<ColourImageStatus>, String> {
    let names: Vec<&str> = value
        .as_array()
        .and_then(|items| items.iter().map(Value::as_str).collect())
        .ok_or_else(|| format!("{SECTION}'s image_status_names is {value}, not a list of names"))?;
    if names.is_empty() {
        return Err(format!(
            "{SECTION}'s image_status_names is empty, so it names no status at all"
        ));
    }
    let mut legend = Vec::with_capacity(names.len());
    for (i, name) in names.iter().enumerate() {
        let status = ColourImageStatus::from_name(name).ok_or_else(|| {
            format!(
                "{SECTION}'s image_status_names[{i}] is {name:?}, not one of {:?}",
                ColourImageStatus::NAMES
            )
        })?;
        if legend.contains(&status) {
            return Err(format!(
                "{SECTION}'s image_status_names[{i}] repeats {name:?}, which already has a code"
            ));
        }
        legend.push(status);
    }
    Ok(legend)
}

/// The `calibration` object as a record, `None` for the state
/// `not_calibrated`. The values are checked by [`validate_colour_model`].
fn parse_calibration(value: &Value) -> Result<Option<ColourCalibrationRecord>, String> {
    let what = format!("{SECTION}'s calibration");
    let state = value
        .get("state")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{what} has no state that is a name"))?;
    match ColourImageStatus::from_name(state) {
        None => Err(format!(
            "{what}.state is {state:?}, not one of {:?}",
            ColourImageStatus::NAMES
        )),
        Some(ColourImageStatus::NotCalibrated) => {
            exact_object(&what, value, &["state"])?;
            Ok(None)
        }
        Some(ColourImageStatus::Calibrated) => {
            let object = exact_object(
                &what,
                value,
                &[
                    "state",
                    "point_count",
                    "observation_count",
                    "image_connected_sets",
                    "held_out_leftover_stops_rgb",
                    "held_out_leftover_common_stops",
                    "held_out_leftover_chromatic_stops",
                    "options",
                ],
            )?;
            let sets = &object["image_connected_sets"];
            let image_connected_sets: Vec<u32> = sets
                .as_array()
                .and_then(|items| {
                    items
                        .iter()
                        .map(|v| v.as_u64().and_then(|v| u32::try_from(v).ok()))
                        .collect()
                })
                .ok_or_else(|| {
                    format!(
                        "{what}.image_connected_sets is not a list of whole numbers that fit \
                         32 bits"
                    )
                })?;
            let leftover = &object["held_out_leftover_stops_rgb"];
            let rgb: Vec<f32> = leftover
                .as_array()
                .filter(|items| items.len() == 3)
                .map(|items| {
                    items
                        .iter()
                        .map(|v| float(&format!("{what}.held_out_leftover_stops_rgb"), v))
                        .collect::<Result<_, _>>()
                })
                .ok_or_else(|| {
                    format!("{what}.held_out_leftover_stops_rgb is {leftover}, not three numbers")
                })??;
            let options_what = format!("{what}.options");
            let options = exact_object(
                &options_what,
                &object["options"],
                &[
                    "min_observations",
                    "min_texels",
                    "trim_share",
                    "max_rounds",
                    "tolerance_stops",
                    "sampler",
                    "anisotropic_threshold",
                ],
            )?;
            let small = |key: &str| {
                count(&options_what, options, key, u64::from(u32::MAX)).map(|v| v as u32)
            };
            let sampler: ReadingSampler = serde_json::from_value(options["sampler"].clone())
                .map_err(|_| {
                    format!(
                        "{options_what}.sampler is {}, not one of \"per_view\", \"bilinear\", \
                         \"bilinear_mip\" and \"anisotropic\"",
                        options["sampler"]
                    )
                })?;
            let threshold = &options["anisotropic_threshold"];
            let anisotropic_threshold = match threshold {
                Value::Null => None,
                other => Some(other.as_f64().ok_or_else(|| {
                    format!("{options_what}.anisotropic_threshold is {other}, not a number or null")
                })?),
            };
            Ok(Some(ColourCalibrationRecord {
                image_connected_sets,
                point_count: count(&what, object, "point_count", u64::MAX)?,
                observation_count: count(&what, object, "observation_count", u64::MAX)?,
                held_out_leftover_stops_rgb: [rgb[0], rgb[1], rgb[2]],
                held_out_leftover_common_stops: float(
                    &format!("{what}.held_out_leftover_common_stops"),
                    &object["held_out_leftover_common_stops"],
                )?,
                held_out_leftover_chromatic_stops: float(
                    &format!("{what}.held_out_leftover_chromatic_stops"),
                    &object["held_out_leftover_chromatic_stops"],
                )?,
                options: StoredColourCalibrationOptions {
                    min_observations: small("min_observations")?,
                    min_texels: small("min_texels")?,
                    trim_share: float(
                        &format!("{options_what}.trim_share"),
                        &options["trim_share"],
                    )?,
                    max_rounds: small("max_rounds")?,
                    tolerance_stops: float(
                        &format!("{options_what}.tolerance_stops"),
                        &options["tolerance_stops"],
                    )?,
                    sampler,
                    anisotropic_threshold,
                },
            }))
        }
    }
}

/// What `colour_model/metadata.json` says beyond the columns: the legend the
/// stored status codes are read through, and the calibration record.
pub(crate) struct ColourModelMetadata {
    pub(crate) legend: Vec<ColourImageStatus>,
    pub(crate) calibration: Option<ColourCalibrationRecord>,
}

/// Parse and check `colour_model/metadata.json` of a file of `image_count`
/// images and `camera_count` cameras: exactly the six keys the format
/// defines, the counts those of the file, `model` and `applied_to` exactly
/// what the format states, a legend of defined names and a calibration
/// object of its state's keys.
pub(crate) fn parse_colour_model_metadata(
    value: &Value,
    image_count: usize,
    camera_count: usize,
) -> Result<ColourModelMetadata, String> {
    let object = exact_object(
        SECTION,
        value,
        &[
            "image_count",
            "camera_count",
            "model",
            "image_status_names",
            "calibration",
            "applied_to",
        ],
    )?;
    for (key, expected) in [("image_count", image_count), ("camera_count", camera_count)] {
        if object[key].as_u64() != Some(expected as u64) {
            return Err(format!(
                "{SECTION}'s {key} is {}, and the file's top-level metadata gives {expected}",
                object[key]
            ));
        }
    }
    if object["model"] != colour_model_definition() {
        return Err(format!(
            "{SECTION}'s model is not the model this format version defines: {}",
            first_difference("model", &object["model"], &colour_model_definition())
        ));
    }
    if object["applied_to"] != applied_to() {
        return Err(format!(
            "{SECTION}'s applied_to is {}, and in this format version it holds exactly the \
             flags {COLOUR_MODEL_APPLIED_TO_NAMES:?}, each false",
            object["applied_to"]
        ));
    }
    Ok(ColourModelMetadata {
        legend: parse_image_status_names(&object["image_status_names"])?,
        calibration: parse_calibration(&object["calibration"])?,
    })
}

/// Where `given` first differs from `expected`, as a sentence naming the
/// path: a key that is extra or missing, or a value that differs.
fn first_difference(path: &str, given: &Value, expected: &Value) -> String {
    match (given, expected) {
        (Value::Object(g), Value::Object(e)) => {
            if let Some(extra) = g.keys().find(|k| !e.contains_key(*k)) {
                return format!("{path} has the key {extra}, which the format does not define");
            }
            for (key, want) in e {
                match g.get(key) {
                    None => return format!("{path} has no {key}"),
                    Some(got) if got != want => {
                        return first_difference(&format!("{path}.{key}"), got, want)
                    }
                    Some(_) => {}
                }
            }
            format!("{path} differs")
        }
        (Value::Array(g), Value::Array(e)) if g.len() == e.len() => g
            .iter()
            .zip(e)
            .enumerate()
            .find(|(_, (got, want))| got != want)
            .map(|(i, (got, want))| first_difference(&format!("{path}[{i}]"), got, want))
            .unwrap_or_else(|| format!("{path} differs")),
        _ => format!("{path} is {given}, and the format states {expected}"),
    }
}

/// The canonical code of each stored status code, resolved through `legend`;
/// a code past the legend's end is refused.
pub(crate) fn resolve_image_status(
    codes: &[u8],
    legend: &[ColourImageStatus],
) -> Result<Vec<u8>, String> {
    codes
        .iter()
        .enumerate()
        .map(|(i, &code)| {
            legend.get(code as usize).map(|s| s.code()).ok_or_else(|| {
                format!(
                    "colour_model/image_status row {i} is {code}, past the {} names its legend \
                     gives",
                    legend.len()
                )
            })
        })
        .collect()
}

/// Whether `value` has the one spelling a file stores: not `-0`, and where it
/// is `NaN`, the bit pattern [`COLOUR_MODEL_NAN`].
fn has_canonical_bits(value: f32) -> bool {
    if value.is_nan() {
        value.to_bits() == COLOUR_MODEL_NAN.to_bits()
    } else {
        !(value == 0.0 && value.is_sign_negative())
    }
}

/// Refuse the column `name` where one of its `values` is not in the one
/// spelling a file stores ([`has_canonical_bits`]).
fn canonical_column(name: &str, mut values: impl Iterator<Item = f32>) -> Result<(), String> {
    match values.position(|v| !has_canonical_bits(v)) {
        Some(at) => Err(format!(
            "colour_model/{name} holds -0 or a NaN of another bit pattern than 0x7FC00000 at \
             value {at}; a file stores +0 and that one NaN"
        )),
        None => Ok(()),
    }
}

/// Validate a colour model against the image and camera counts of the
/// reconstruction it belongs to.
///
/// Checks that each column has its shape for `image_count` images and
/// `camera_count` cameras; that every exposure offset, channel offset,
/// vignetting coefficient and covered radius is finite; that each image's
/// channel offsets sum to zero within
/// [`COLOUR_CHANNEL_OFFSET_SUM_TOLERANCE`]; that no covered radius is
/// negative; that every status is a canonical [`ColourImageStatus`] code;
/// that an image that is not calibrated holds the identity record, exposure
/// and channel offsets `0` and standard errors `NaN`; that a calibrated
/// image's standard errors are three finite values that are not negative or
/// three `NaN`; that no value is `-0` and every `NaN` has the bit pattern
/// `0x7FC00000` ([`ColourModelColumns::canonicalize`] makes them so); and
/// that the calibration record is present exactly when some
/// image is calibrated, with one connected set per image, a held-out
/// leftover that is finite and not negative, and options in their ranges.
///
/// Read, write and verify all route through this, so the three enforce the
/// same rules.
pub fn validate_colour_model(
    columns: &ColourModelColumns,
    image_count: usize,
    camera_count: usize,
) -> Result<(), String> {
    let (n, c) = (image_count, camera_count);
    let shapes: [(&str, &[usize], Vec<usize>); 6] = [
        (
            "image_exposure_offsets",
            columns.image_exposure_offsets.shape(),
            vec![n],
        ),
        (
            "image_channel_offsets_rgb",
            columns.image_channel_offsets_rgb.shape(),
            vec![n, 3],
        ),
        ("image_status", columns.image_status.shape(), vec![n]),
        (
            "image_record_standard_errors_rgb",
            columns.image_record_standard_errors_rgb.shape(),
            vec![n, 3],
        ),
        (
            "camera_vignetting_rgb_r2_r4_r6",
            columns.camera_vignetting_rgb_r2_r4_r6.shape(),
            vec![c, 3, 3],
        ),
        (
            "camera_vignetting_covered_radii",
            columns.camera_vignetting_covered_radii.shape(),
            vec![c],
        ),
    ];
    for (name, shape, expected) in shapes {
        if shape != expected.as_slice() {
            return Err(format!(
                "colour_model/{name} has shape {shape:?}, not {expected:?} for {n} images and \
                 {c} cameras"
            ));
        }
    }

    // One spelling per value: no `-0`, and one bit pattern for `NaN`.
    canonical_column(
        "image_exposure_offsets",
        columns.image_exposure_offsets.iter().copied(),
    )?;
    canonical_column(
        "image_channel_offsets_rgb",
        columns.image_channel_offsets_rgb.iter().copied(),
    )?;
    canonical_column(
        "image_record_standard_errors_rgb",
        columns.image_record_standard_errors_rgb.iter().copied(),
    )?;
    canonical_column(
        "camera_vignetting_rgb_r2_r4_r6",
        columns.camera_vignetting_rgb_r2_r4_r6.iter().copied(),
    )?;
    canonical_column(
        "camera_vignetting_covered_radii",
        columns.camera_vignetting_covered_radii.iter().copied(),
    )?;

    let mut calibrated_images = 0usize;
    for i in 0..n {
        let exposure = columns.image_exposure_offsets[i];
        let channels = [0, 1, 2].map(|k| columns.image_channel_offsets_rgb[[i, k]]);
        let errors = [0, 1, 2].map(|k| columns.image_record_standard_errors_rgb[[i, k]]);
        if !exposure.is_finite() {
            return Err(format!(
                "colour_model/image_exposure_offsets row {i} is not finite: {exposure}"
            ));
        }
        if channels.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "colour_model/image_channel_offsets_rgb row {i} is not finite: {channels:?}"
            ));
        }
        let sum: f32 = channels.iter().sum();
        if sum.abs() > COLOUR_CHANNEL_OFFSET_SUM_TOLERANCE {
            return Err(format!(
                "colour_model/image_channel_offsets_rgb row {i} sums to {sum} stops, and the \
                 three channel offsets of an image sum to 0 (within \
                 {COLOUR_CHANNEL_OFFSET_SUM_TOLERANCE})"
            ));
        }
        let code = columns.image_status[i];
        let Some(status) = ColourImageStatus::from_code(code) else {
            return Err(format!(
                "colour_model/image_status row {i} is {code}, past the {} names its legend gives",
                ColourImageStatus::ALL.len()
            ));
        };
        match status {
            ColourImageStatus::NotCalibrated => {
                if exposure != 0.0 || channels.iter().any(|&v| v != 0.0) {
                    return Err(format!(
                        "image {i} is not calibrated and its record is exposure offset \
                         {exposure}, channel offsets {channels:?}; an image that is not \
                         calibrated holds the identity record, all 0"
                    ));
                }
                if errors.iter().any(|e| !e.is_nan()) {
                    return Err(format!(
                        "colour_model/image_record_standard_errors_rgb row {i} is {errors:?} \
                         on an image that is not calibrated, which has no fitted record \
                         (expected NaN)"
                    ));
                }
            }
            ColourImageStatus::Calibrated => {
                calibrated_images += 1;
                let all_nan = errors.iter().all(|e| e.is_nan());
                let all_known = errors.iter().all(|e| e.is_finite() && *e >= 0.0);
                if !all_nan && !all_known {
                    return Err(format!(
                        "colour_model/image_record_standard_errors_rgb row {i} is {errors:?}; \
                         a row is three finite values that are not negative, or three NaN \
                         where the standard error is not known"
                    ));
                }
            }
        }
    }
    for k in 0..c {
        if columns
            .camera_vignetting_rgb_r2_r4_r6
            .index_axis(ndarray::Axis(0), k)
            .iter()
            .any(|a| !a.is_finite())
        {
            return Err(format!(
                "colour_model/camera_vignetting_rgb_r2_r4_r6 camera {k} is not finite"
            ));
        }
        let radius = columns.camera_vignetting_covered_radii[k];
        if !(radius.is_finite() && radius >= 0.0) {
            return Err(format!(
                "colour_model/camera_vignetting_covered_radii row {k} is {radius}; a covered \
                 radius is finite and not negative"
            ));
        }
    }

    let what = format!("{SECTION}'s calibration");
    let Some(record) = &columns.calibration else {
        if calibrated_images > 0 {
            return Err(format!(
                "{what}.state is \"not_calibrated\", but {calibrated_images} images are \
                 calibrated; the state is \"calibrated\" exactly when some image is"
            ));
        }
        return Ok(());
    };
    if calibrated_images == 0 {
        return Err(format!(
            "{what}.state is \"calibrated\", but no image is calibrated; the state is \
             \"calibrated\" exactly when some image is"
        ));
    }
    if record.image_connected_sets.len() != n {
        return Err(format!(
            "{what}.image_connected_sets has {} entries, not one for each of the {n} images",
            record.image_connected_sets.len()
        ));
    }
    let leftovers = record.held_out_leftover_stops_rgb.into_iter().chain([
        record.held_out_leftover_common_stops,
        record.held_out_leftover_chromatic_stops,
    ]);
    for (name, value) in [
        "held_out_leftover_stops_rgb[0]",
        "held_out_leftover_stops_rgb[1]",
        "held_out_leftover_stops_rgb[2]",
        "held_out_leftover_common_stops",
        "held_out_leftover_chromatic_stops",
    ]
    .into_iter()
    .zip(leftovers)
    {
        if !(value.is_finite() && value >= 0.0 && has_canonical_bits(value)) {
            return Err(format!(
                "{what}.{name} is {value}; a held-out leftover is a finite number of stops, 0 \
                 or more, with 0 stored as +0"
            ));
        }
    }
    let options = &record.options;
    let refuse = |why: String| Err(format!("{what}.options.{why}"));
    if options.min_observations < 2 {
        return refuse(format!(
            "min_observations is {}; it is at least 2",
            options.min_observations
        ));
    }
    if options.min_texels < 1 {
        return refuse("min_texels is 0; it is at least 1".to_string());
    }
    if !(options.trim_share > 0.0 && options.trim_share <= 1.0) {
        return refuse(format!(
            "trim_share is {}; it is greater than 0 and at most 1",
            options.trim_share
        ));
    }
    if options.max_rounds < 1 {
        return refuse("max_rounds is 0; it is at least 1".to_string());
    }
    if !(options.tolerance_stops.is_finite()
        && options.tolerance_stops >= 0.0
        && has_canonical_bits(options.tolerance_stops))
    {
        return refuse(format!(
            "tolerance_stops is {}; it is a finite number, 0 or more",
            options.tolerance_stops
        ));
    }
    match (options.sampler, options.anisotropic_threshold) {
        (ReadingSampler::PerView, Some(a))
            if a.is_finite() && !(a == 0.0 && a.is_sign_negative()) =>
        {
            Ok(())
        }
        (ReadingSampler::PerView, other) => refuse(format!(
            "anisotropic_threshold is {other:?}; with the sampler \"per_view\" it is a finite \
             number"
        )),
        (_, None) => Ok(()),
        (sampler, Some(a)) => refuse(format!(
            "anisotropic_threshold is {a} with the sampler {sampler:?}; it is null for every \
             sampler but \"per_view\""
        )),
    }
}
