// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The JSON text of a `.sfmr-patch.json` file: parsing it into
//! [`SfmrPatchData`], and laying a value out as text.
//!
//! The text is laid out for a person to read: one key per line, each grid one
//! row per line, and the bitmap and the visibility bits as one string per row.
//! A reader accepts any JSON layout of the same keys and values.

use ndarray::{Array2, Array3};
use serde::Deserialize;
use sfmtool_archive_io::check_read_version;
use sfmtool_sfmr_format::PatchSurfaceStatus;

use crate::types::*;

/// The texel pixels are written to a hundredth of a pixel, so rounding moves a
/// pixel by at most `0.005` px in each coordinate, a small share of the tenths
/// of a pixel to which a keypoint locates a patch, and a coordinate is six or
/// seven characters rather than up to nine.
const TEXEL_PIXEL_SCALE: f64 = 100.0;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FileJson {
    #[serde(rename = "format")]
    _format: String,
    #[serde(rename = "version")]
    _version: u32,
    source: SourceJson,
    point: PointJson,
    patch_frame: FrameJson,
    resolution: usize,
    patch_surface: Option<SurfaceJson>,
    patch_bitmap_y_x_rgba: Option<Vec<String>>,
    reference_observation: Option<usize>,
    observations: Vec<ObservationJson>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceJson {
    content_xxh128: Option<String>,
    point_index: u64,
    world_space_unit: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PointJson {
    position_xyzw: [f64; 4],
    color_rgb: [u8; 3],
    rms_reprojection_error_px: f64,
    normal_confidence: Option<u8>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FrameJson {
    u_halfvec_xyz: [f32; 3],
    v_halfvec_xyz: [f32; 3],
    normal_xyz: [f64; 3],
    half_extent: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SurfaceJson {
    status: String,
    height_codes_y_x: Vec<Vec<i8>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservationJson {
    image_name: String,
    keypoint_xy: [f32; 2],
    camera_center_xyz: [f64; 3],
    patch_visibility_y_x: Option<Vec<String>>,
    texel_pixels_y_x_xy: Vec<Vec<Option<[f32; 2]>>>,
}

/// The `format` and `version` keys alone, read before the rest so a file of
/// another version is refused as that rather than for a key it lacks.
#[derive(Deserialize)]
struct Header {
    format: Option<String>,
    version: Option<u64>,
}

/// Parse the text of a file, refusing one that breaks a rule of the format.
pub(crate) fn parse(text: &str) -> Result<SfmrPatchData, SfmrPatchError> {
    let header: Header = serde_json::from_str(text)?;
    check_header(header.format.as_deref(), header.version)?;
    let file: FileJson = serde_json::from_str(text)?;
    let (normal_xyz, half_extent) = (file.patch_frame.normal_xyz, file.patch_frame.half_extent);
    let data = from_json(file)?;
    data.validate().map_err(SfmrPatchError::InvalidFormat)?;
    data.check_derived_frame(normal_xyz, half_extent)
        .map_err(SfmrPatchError::InvalidFormat)?;
    Ok(data)
}

/// Refuse a file that is not this format, or not a version this build reads.
fn check_header(format: Option<&str>, version: Option<u64>) -> Result<(), SfmrPatchError> {
    if format != Some(SFMR_PATCH_FORMAT_NAME) {
        return Err(SfmrPatchError::InvalidFormat(format!(
            "the file's format is {format:?}, not \"{SFMR_PATCH_FORMAT_NAME}\""
        )));
    }
    let version = version
        .ok_or_else(|| SfmrPatchError::InvalidFormat("the file has no version".to_string()))?;
    check_read_version::<SFMR_PATCH_FORMAT_VERSION, SFMR_PATCH_FORMAT_VERSION>(version).map_err(
        |_| {
            SfmrPatchError::InvalidFormat(format!(
                "unsupported .sfmr-patch.json format version {version} (this build reads version \
                 {SFMR_PATCH_FORMAT_VERSION})"
            ))
        },
    )
}

/// The value a parsed file holds, with every grid checked for its shape.
fn from_json(file: FileJson) -> Result<SfmrPatchData, SfmrPatchError> {
    let invalid = SfmrPatchError::InvalidFormat;
    let r = file.resolution;
    // Before any grid is sized by it, so a file cannot make the reader
    // allocate more than the largest grid the format allows.
    check_resolution(r).map_err(invalid)?;
    Ok(SfmrPatchData {
        source: SfmrPatchSource {
            content_xxh128: file.source.content_xxh128,
            point_index: file.source.point_index,
            world_space_unit: file.source.world_space_unit,
        },
        position_xyzw: file.point.position_xyzw,
        color_rgb: file.point.color_rgb,
        rms_reprojection_error_px: file.point.rms_reprojection_error_px,
        normal_confidence: file.point.normal_confidence,
        patch_u_halfvec_xyz: file.patch_frame.u_halfvec_xyz,
        patch_v_halfvec_xyz: file.patch_frame.v_halfvec_xyz,
        resolution: r,
        patch_surface: file
            .patch_surface
            .map(|s| -> Result<_, SfmrPatchError> {
                let status = PatchSurfaceStatus::from_name(&s.status).ok_or_else(|| {
                    invalid(format!(
                        "patch_surface.status is {:?}, not one of {:?}",
                        s.status,
                        PatchSurfaceStatus::NAMES
                    ))
                })?;
                let height_codes_y_x =
                    grid(s.height_codes_y_x, r, "patch_surface.height_codes_y_x")?;
                Ok(SfmrPatchSurface {
                    status,
                    height_codes_y_x,
                })
            })
            .transpose()?,
        patch_bitmap_y_x_rgba: file
            .patch_bitmap_y_x_rgba
            .map(|rows| parse_bitmap(&rows, r))
            .transpose()?,
        reference_observation: file.reference_observation,
        observations: file
            .observations
            .into_iter()
            .enumerate()
            .map(|(k, o)| -> Result<_, SfmrPatchError> {
                let patch_visibility_y_x = o
                    .patch_visibility_y_x
                    .map(|rows| parse_visibility(&rows, r, k))
                    .transpose()?;
                let rows = check_rows(
                    &o.texel_pixels_y_x_xy,
                    r,
                    &format!("observation {k}'s texel_pixels_y_x_xy"),
                )?;
                let mut pixels = Array3::<f32>::from_elem((r, r, 2), f32::NAN);
                for (y, row) in rows.iter().enumerate() {
                    for (x, pixel) in row.iter().enumerate() {
                        if let Some([px, py]) = pixel {
                            pixels[[y, x, 0]] = *px;
                            pixels[[y, x, 1]] = *py;
                        }
                    }
                }
                Ok(SfmrPatchObservation {
                    image_name: o.image_name,
                    keypoint_xy: o.keypoint_xy,
                    camera_center_xyz: o.camera_center_xyz,
                    patch_visibility_y_x,
                    texel_pixels_y_x_xy: pixels,
                })
            })
            .collect::<Result<_, _>>()?,
    })
}

/// Check that `rows` is `r` rows of `r` entries each.
fn check_rows<'a, T>(
    rows: &'a [Vec<T>],
    r: usize,
    what: &str,
) -> Result<&'a [Vec<T>], SfmrPatchError> {
    if rows.len() != r {
        return Err(SfmrPatchError::InvalidFormat(format!(
            "{what} has {} rows, not {r}",
            rows.len()
        )));
    }
    if let Some((y, row)) = rows.iter().enumerate().find(|(_, row)| row.len() != r) {
        return Err(SfmrPatchError::InvalidFormat(format!(
            "{what} row {y} has {} entries, not {r}",
            row.len()
        )));
    }
    Ok(rows)
}

/// An `r × r` grid of numbers.
fn grid<T: Copy>(rows: Vec<Vec<T>>, r: usize, what: &str) -> Result<Array2<T>, SfmrPatchError> {
    check_rows(&rows, r, what)?;
    let flat: Vec<T> = rows.into_iter().flatten().collect();
    Ok(Array2::from_shape_vec((r, r), flat).expect("r rows of r entries"))
}

/// The bitmap: `r` strings of `8 r` hex digits, `RRGGBBAA` per texel.
fn parse_bitmap(rows: &[String], r: usize) -> Result<Array3<u8>, SfmrPatchError> {
    let invalid = SfmrPatchError::InvalidFormat;
    if rows.len() != r {
        return Err(invalid(format!(
            "patch_bitmap_y_x_rgba has {} rows, not {r}",
            rows.len()
        )));
    }
    if let Some((y, row)) = rows.iter().enumerate().find(|(_, row)| row.len() != 8 * r) {
        return Err(invalid(format!(
            "patch_bitmap_y_x_rgba row {y} has {} characters, not {} (8 hex digits a texel)",
            row.chars().count(),
            8 * r
        )));
    }
    let mut bitmap = Array3::<u8>::zeros((r, r, 4));
    for (y, row) in rows.iter().enumerate() {
        let bytes = row.as_bytes();
        for (i, pair) in bytes.as_chunks::<2>().0.iter().enumerate() {
            let value = std::str::from_utf8(pair.as_slice())
                .ok()
                .filter(|s| s.bytes().all(|b| b.is_ascii_hexdigit()))
                .and_then(|s| u8::from_str_radix(s, 16).ok())
                .ok_or_else(|| {
                    invalid(format!(
                        "patch_bitmap_y_x_rgba row {y} holds {:?}, not two hex digits, at \
                         character {}",
                        String::from_utf8_lossy(pair.as_slice()),
                        2 * i
                    ))
                })?;
            bitmap[[y, i / 4, i % 4]] = value;
        }
    }
    Ok(bitmap)
}

/// One observation's visibility bits: `r` strings of `r` characters, `1`
/// where the photograph shows the texel and `0` where it does not.
fn parse_visibility(rows: &[String], r: usize, k: usize) -> Result<Array2<bool>, SfmrPatchError> {
    let invalid = SfmrPatchError::InvalidFormat;
    if rows.len() != r {
        return Err(invalid(format!(
            "observation {k}'s patch_visibility_y_x has {} rows, not {r}",
            rows.len()
        )));
    }
    if let Some((y, row)) = rows
        .iter()
        .enumerate()
        .find(|(_, row)| row.len() != r || !row.bytes().all(|b| b == b'0' || b == b'1'))
    {
        return Err(invalid(format!(
            "observation {k}'s patch_visibility_y_x row {y} is {row:?}, not {r} characters \
             each 0 or 1"
        )));
    }
    let mut bits = Array2::<bool>::from_elem((r, r), false);
    for (y, row) in rows.iter().enumerate() {
        for (x, b) in row.bytes().enumerate() {
            bits[[y, x]] = b == b'1';
        }
    }
    Ok(bits)
}

/// A number as JSON: the shortest decimal that reads back to the same value.
fn number<T: serde::Serialize>(value: T) -> String {
    serde_json::to_string(&value).expect("a finite number serializes")
}

/// A string as JSON.
fn string(value: &str) -> String {
    serde_json::to_string(value).expect("a string serializes")
}

/// `[a, b, c]` of numbers on one line.
fn numbers<T: serde::Serialize + Copy>(values: &[T]) -> String {
    let items: Vec<String> = values.iter().map(|&v| number(v)).collect();
    format!("[{}]", items.join(", "))
}

/// `null`, or a value.
fn or_null(value: Option<String>) -> String {
    value.unwrap_or_else(|| "null".to_string())
}

/// A list of already-formatted items, one per line at `indent`, closed at
/// `indent - 2`.
fn block(items: &[String], indent: usize) -> String {
    let pad = " ".repeat(indent);
    let close = " ".repeat(indent - 2);
    format!(
        "[\n{}\n{close}]",
        items
            .iter()
            .map(|item| format!("{pad}{item}"))
            .collect::<Vec<_>>()
            .join(",\n")
    )
}

/// A texel pixel rounded to [`TEXEL_PIXEL_SCALE`], as JSON.
fn texel_pixel(value: f32) -> String {
    number((f64::from(value) * TEXEL_PIXEL_SCALE).round() / TEXEL_PIXEL_SCALE)
}

/// The text a writer writes for `data`, which has been validated.
pub(crate) fn to_text(data: &SfmrPatchData) -> String {
    let r = data.resolution;
    let mut out = String::new();
    let mut line = |indent: usize, text: String| {
        out.push_str(&" ".repeat(indent));
        out.push_str(&text);
        out.push('\n');
    };
    line(0, "{".to_string());
    line(
        2,
        format!("\"format\": {},", string(SFMR_PATCH_FORMAT_NAME)),
    );
    line(2, format!("\"version\": {SFMR_PATCH_FORMAT_VERSION},"));
    line(2, "\"source\": {".to_string());
    line(
        4,
        format!(
            "\"content_xxh128\": {},",
            or_null(data.source.content_xxh128.as_deref().map(string))
        ),
    );
    line(4, format!("\"point_index\": {},", data.source.point_index));
    line(
        4,
        format!(
            "\"world_space_unit\": {}",
            or_null(data.source.world_space_unit.as_deref().map(string))
        ),
    );
    line(2, "},".to_string());
    line(2, "\"point\": {".to_string());
    line(
        4,
        format!("\"position_xyzw\": {},", numbers(&data.position_xyzw)),
    );
    line(4, format!("\"color_rgb\": {},", numbers(&data.color_rgb)));
    line(
        4,
        format!(
            "\"rms_reprojection_error_px\": {},",
            number(data.rms_reprojection_error_px)
        ),
    );
    line(
        4,
        format!(
            "\"normal_confidence\": {}",
            or_null(data.normal_confidence.map(|c| c.to_string()))
        ),
    );
    line(2, "},".to_string());
    line(2, "\"patch_frame\": {".to_string());
    line(
        4,
        format!("\"u_halfvec_xyz\": {},", numbers(&data.patch_u_halfvec_xyz)),
    );
    line(
        4,
        format!("\"v_halfvec_xyz\": {},", numbers(&data.patch_v_halfvec_xyz)),
    );
    let normal = data
        .patch_normal()
        .expect("a validated frame gives a normal");
    line(4, format!("\"normal_xyz\": {},", numbers(&normal)));
    line(
        4,
        format!("\"half_extent\": {}", number(data.patch_half_extent())),
    );
    line(2, "},".to_string());
    line(2, format!("\"resolution\": {r},"));
    match &data.patch_surface {
        Some(surface) => {
            line(2, "\"patch_surface\": {".to_string());
            line(4, format!("\"status\": {},", string(surface.status.name())));
            let rows: Vec<String> = surface
                .height_codes_y_x
                .rows()
                .into_iter()
                .map(|row| numbers(&row.to_vec()))
                .collect();
            line(4, format!("\"height_codes_y_x\": {}", block(&rows, 6)));
            line(2, "},".to_string());
        }
        None => line(2, "\"patch_surface\": null,".to_string()),
    }
    match &data.patch_bitmap_y_x_rgba {
        Some(bitmap) => {
            let rows: Vec<String> = (0..r)
                .map(|y| {
                    let hex: String = (0..r)
                        .flat_map(|x| (0..4).map(move |c| (x, c)))
                        .map(|(x, c)| format!("{:02x}", bitmap[[y, x, c]]))
                        .collect();
                    string(&hex)
                })
                .collect();
            line(
                2,
                format!("\"patch_bitmap_y_x_rgba\": {},", block(&rows, 4)),
            );
        }
        None => line(2, "\"patch_bitmap_y_x_rgba\": null,".to_string()),
    }
    line(
        2,
        format!(
            "\"reference_observation\": {},",
            or_null(data.reference_observation.map(|k| k.to_string()))
        ),
    );
    line(2, "\"observations\": [".to_string());
    let m = data.observations.len();
    for (k, obs) in data.observations.iter().enumerate() {
        line(4, "{".to_string());
        line(6, format!("\"image_name\": {},", string(&obs.image_name)));
        line(
            6,
            format!("\"keypoint_xy\": {},", numbers(&obs.keypoint_xy)),
        );
        line(
            6,
            format!(
                "\"camera_center_xyz\": {},",
                numbers(&obs.camera_center_xyz)
            ),
        );
        match &obs.patch_visibility_y_x {
            Some(bits) => {
                let rows: Vec<String> = bits
                    .rows()
                    .into_iter()
                    .map(|row| {
                        string(
                            &row.iter()
                                .map(|&b| if b { '1' } else { '0' })
                                .collect::<String>(),
                        )
                    })
                    .collect();
                line(6, format!("\"patch_visibility_y_x\": {},", block(&rows, 8)));
            }
            None => line(6, "\"patch_visibility_y_x\": null,".to_string()),
        }
        let rows: Vec<String> = (0..r)
            .map(|y| {
                let items: Vec<String> = (0..r)
                    .map(|x| {
                        let (px, py) = (
                            obs.texel_pixels_y_x_xy[[y, x, 0]],
                            obs.texel_pixels_y_x_xy[[y, x, 1]],
                        );
                        if px.is_nan() || py.is_nan() {
                            "null".to_string()
                        } else {
                            format!("[{}, {}]", texel_pixel(px), texel_pixel(py))
                        }
                    })
                    .collect();
                format!("[{}]", items.join(", "))
            })
            .collect();
        line(6, format!("\"texel_pixels_y_x_xy\": {}", block(&rows, 8)));
        line(4, if k + 1 < m { "}," } else { "}" }.to_string());
    }
    line(2, "]".to_string());
    line(0, "}".to_string());
    out
}
