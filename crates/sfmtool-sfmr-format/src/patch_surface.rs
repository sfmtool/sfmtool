// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The optional patch surface: a per-point height field and per-observation
//! visibility bits, on the patch's own `R × R` texel grid.
//!
//! `points3d/patch_height_codes_y_x.{N}.{R}.{R}.int8.zst` holds one code per
//! texel: `−128` ([`PATCH_HEIGHT_EXCLUDED`]) for a texel that is not part of
//! the patch, and `−127` to `127` for a height along the patch frame's own
//! normal, in half-extents, on the curve `h = code · (32 + |code|) / 20193`
//! ([`decode_patch_height`], [`encode_patch_height`]).
//! `tracks/patch_visibility_y_x_bits.{M}.{B}.uint8.zst` holds one bit per
//! texel per observation, packed in texel order `y · R + x`, least
//! significant bit first, `B = ⌈R² / 8⌉` bytes a row, the bits after `R² − 1`
//! zero ([`pack_visibility_bits`], [`unpack_visibility_bits`]).
//! `points3d/patch_surface_status.{N}.uint8.zst` holds one
//! [`PatchSurfaceStatus`] per point: whether its rows state a measured
//! surface. A file holds all three or none, flagged by
//! `points3d/metadata.json`'s `has_patch_surface` with
//! `patch_surface_resolution` beside it. See
//! `specs/formats/sfmr-file-format.md` § "Patch surface".

use ndarray::{Array1, Array2, Array3};

/// The code of an **excluded texel**: a texel of the patch's square that is
/// not part of the patch.
pub const PATCH_HEIGHT_EXCLUDED: i8 = -128;

/// The numerator and denominator of the height curve: `h(code) = code · (32 +
/// |code|) / 20193`, so `h(±127) = ±1` exactly (`127 · 159 = 20193`).
const CURVE_OFFSET: i32 = 32;
const CURVE_DENOMINATOR: i32 = 20193;

/// The prefix of the height entry, whatever its `N` and `R`.
pub(crate) const HEIGHT_CODES_PREFIX: &str = "points3d/patch_height_codes_y_x.";
/// The prefix of the visibility entry, whatever its `M` and `B`.
pub(crate) const VISIBILITY_PREFIX: &str = "tracks/patch_visibility_y_x_bits.";
/// The prefix of the status entry, whatever its `N`.
pub(crate) const STATUS_PREFIX: &str = "points3d/patch_surface_status.";

/// What a point's rows of the patch surface state, stored as one `uint8` a
/// point in `points3d/patch_surface_status`.
///
/// The stored column is numeric, and a file reads its codes through the
/// `patch_surface_status_names` legend in `points3d/metadata.json`: a stored
/// code is an index into that list. A reader resolves every code through it
/// and hands back the canonical numbering this enum defines, and a writer
/// states the canonical legend ([`Self::NAMES`]), so in memory there is one
/// numbering. A canonical code other than the two below is refused by the
/// writer and by the validation every path shares
/// ([`validate_patch_surface`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PatchSurfaceStatus {
    /// No measurement of this patch's surface is stored: the patch is the flat
    /// square of its frame. Its height row and its observations' visibility
    /// rows are the default rows, or zero rows for a point with no patch
    /// surface ([`point_has_patch_surface`]).
    Unmeasured = 0,
    /// The height row and the visibility rows state a surface. Its rows may
    /// equal the default rows: a producer may measure a flat patch that every
    /// observation sees whole.
    Measured = 1,
}

impl PatchSurfaceStatus {
    /// Every status this format defines, in canonical order: a status's
    /// position here is its [`Self::code`].
    pub const ALL: [PatchSurfaceStatus; 2] = [Self::Unmeasured, Self::Measured];

    /// The canonical legend, one name per entry of [`Self::ALL`].
    pub const NAMES: [&'static str; 2] = ["unmeasured", "measured"];

    /// The legend name for this status.
    pub const fn name(self) -> &'static str {
        Self::NAMES[self.code() as usize]
    }

    /// The status a legend name denotes, or `None` for a name this format
    /// does not define.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.name() == name)
    }

    /// The canonical code: `0` for [`Self::Unmeasured`], `1` for
    /// [`Self::Measured`].
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// The status a stored code stands for, or `None` for a code the format
    /// does not define.
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Unmeasured),
            1 => Some(Self::Measured),
            _ => None,
        }
    }
}

impl TryFrom<u8> for PatchSurfaceStatus {
    type Error = String;

    /// [`PatchSurfaceStatus::from_code`], with a message for a code the format
    /// does not define.
    fn try_from(code: u8) -> Result<Self, String> {
        Self::from_code(code).ok_or_else(|| {
            format!("a patch surface status is 0 (unmeasured) or 1 (measured), and {code} is not")
        })
    }
}

/// `points3d/metadata.json`'s `patch_height_coding.excluded_code`: the code
/// of an excluded texel, [`PATCH_HEIGHT_EXCLUDED`].
pub const PATCH_HEIGHT_CODING_EXCLUDED_CODE: i8 = PATCH_HEIGHT_EXCLUDED;
/// `points3d/metadata.json`'s `patch_height_coding.formula`: what every other
/// code stands for.
pub const PATCH_HEIGHT_CODING_FORMULA: &str =
    "height = code * (32 + abs(code)) / 20193 as a real number, for each code from -127 to 127";
/// `points3d/metadata.json`'s `patch_height_coding.excluded`: what the
/// excluded code means.
pub const PATCH_HEIGHT_CODING_EXCLUDED: &str =
    "a texel holding excluded_code is not part of the patch and has no height";
/// `points3d/metadata.json`'s `patch_height_coding.unit`: what a height is
/// measured in, from where, and along which direction.
pub const PATCH_HEIGHT_CODING_UNIT: &str =
    "patch half-extents sqrt(|cross(u, v)|), measured from the flat patch square along the \
     patch normal normalize(cross(u, v)), where u and v are the point's rows of \
     patch_u_halfvec_xyz and patch_v_halfvec_xyz";

/// `tracks/metadata.json`'s `patch_visibility_coding.bit_index`.
pub const PATCH_VISIBILITY_CODING_BIT_INDEX: &str =
    "bit i of an observation's row is texel (y, x) of its point's patch, \
     i = y * patch_surface_resolution + x";
/// `tracks/metadata.json`'s `patch_visibility_coding.bit_order`.
pub const PATCH_VISIBILITY_CODING_BIT_ORDER: &str =
    "bit i is bit (i mod 8) of byte floor(i / 8) of the row, bit 0 the least significant";
/// `tracks/metadata.json`'s `patch_visibility_coding.padding`.
pub const PATCH_VISIBILITY_CODING_PADDING: &str =
    "the bits of the last byte of a row after the last texel are 0";
/// `tracks/metadata.json`'s `patch_visibility_coding.meaning`.
pub const PATCH_VISIBILITY_CODING_MEANING: &str =
    "1 where the observation's photograph shows the patch's surface at the texel, \
     0 elsewhere and at every excluded texel";

/// The `patch_height_coding` object `points3d/metadata.json` holds, exactly,
/// with the patch surface.
pub(crate) fn patch_height_coding() -> serde_json::Value {
    serde_json::json!({
        "excluded_code": PATCH_HEIGHT_CODING_EXCLUDED_CODE,
        "excluded": PATCH_HEIGHT_CODING_EXCLUDED,
        "formula": PATCH_HEIGHT_CODING_FORMULA,
        "unit": PATCH_HEIGHT_CODING_UNIT,
    })
}

/// The `patch_visibility_coding` object `tracks/metadata.json` holds,
/// exactly, with the patch surface.
pub(crate) fn patch_visibility_coding() -> serde_json::Value {
    serde_json::json!({
        "bit_index": PATCH_VISIBILITY_CODING_BIT_INDEX,
        "bit_order": PATCH_VISIBILITY_CODING_BIT_ORDER,
        "padding": PATCH_VISIBILITY_CODING_PADDING,
        "meaning": PATCH_VISIBILITY_CODING_MEANING,
    })
}

/// Why `value`, a section metadata's `key`, is not exactly `expected`: a
/// missing object, a key that is missing or extra, or a value that differs.
/// The coding objects are checked documentation, not parameters.
fn coding_error(
    section: &str,
    key: &str,
    value: Option<&serde_json::Value>,
    expected: &serde_json::Value,
) -> Option<String> {
    let Some(value) = value else {
        return Some(format!(
            "{section} sets the patch surface and carries no {key}"
        ));
    };
    let (Some(given), Some(wanted)) = (value.as_object(), expected.as_object()) else {
        return Some(format!("{section}'s {key} is {value}, not an object"));
    };
    if let Some(extra) = given.keys().find(|k| !wanted.contains_key(*k)) {
        return Some(format!(
            "{section}'s {key} has the key {extra}, which the format does not define"
        ));
    }
    wanted.iter().find_map(|(k, want)| match given.get(k) {
        None => Some(format!("{section}'s {key} has no {k}")),
        Some(got) if got != want => Some(format!(
            "{section}'s {key}.{k} is {got}, and the format states {want}"
        )),
        Some(_) => None,
    })
}

/// The status each legend name denotes, in the order given: the legend a
/// stored `patch_surface_status` code indexes. A legend names at least one
/// status, only statuses this format defines, and each of them once.
pub(crate) fn parse_patch_surface_status_names<S: AsRef<str>>(
    names: &[S],
) -> Result<Vec<PatchSurfaceStatus>, String> {
    if names.is_empty() {
        return Err("patch_surface_status_names is empty, so it names no status at all".into());
    }
    let mut legend = Vec::with_capacity(names.len());
    for (i, name) in names.iter().enumerate() {
        let name = name.as_ref();
        let status = PatchSurfaceStatus::from_name(name).ok_or_else(|| {
            format!(
                "patch_surface_status_names[{i}] is {name:?}, not one of {:?}",
                PatchSurfaceStatus::NAMES
            )
        })?;
        if legend.contains(&status) {
            return Err(format!(
                "patch_surface_status_names[{i}] repeats {name:?}, which already has a code"
            ));
        }
        legend.push(status);
    }
    Ok(legend)
}

/// The `patch_surface_status_names` legend of a `points3d/metadata.json`
/// that flags the patch surface. The legend is part of that metadata entry,
/// inside the `points3d` section hash.
pub(crate) fn read_patch_surface_status_legend(
    points3d_meta: &serde_json::Value,
) -> Result<Vec<PatchSurfaceStatus>, String> {
    let value = points3d_meta
        .get("patch_surface_status_names")
        .ok_or_else(|| {
            "points3d/metadata.json sets has_patch_surface but carries no \
             patch_surface_status_names to read the status codes through"
                .to_string()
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
            format!(
                "points3d/metadata.json's patch_surface_status_names is {value}, not a list of \
                 names"
            )
        })?;
    parse_patch_surface_status_names(&names)
}

/// The canonical code of each stored status code, resolved through `legend`;
/// a code past the legend's end is refused.
pub(crate) fn resolve_patch_surface_status(
    codes: &[u8],
    legend: &[PatchSurfaceStatus],
) -> Result<Vec<u8>, String> {
    codes
        .iter()
        .enumerate()
        .map(|(p, &code)| {
            legend.get(code as usize).map(|s| s.code()).ok_or_else(|| {
                format!(
                    "points3d/patch_surface_status point {p} is {code}, past the {} names its \
                     legend gives",
                    legend.len()
                )
            })
        })
        .collect()
}

/// Why `points3d/metadata.json`'s `patch_height_coding` is refused in a file
/// that flags the patch surface, or `None` where it is exactly
/// [`patch_height_coding`]. Its presence in a file that does not is
/// [`patch_surface_keys`]'s to refuse.
pub(crate) fn patch_height_coding_error(points3d_meta: &serde_json::Value) -> Option<String> {
    coding_error(
        "points3d/metadata.json",
        "patch_height_coding",
        points3d_meta.get("patch_height_coding"),
        &patch_height_coding(),
    )
}

/// Why `tracks/metadata.json`'s `patch_visibility_coding` is refused in a
/// file of `version` whose points section `flagged` the patch surface, or
/// `None`: present exactly with the patch surface, and then exactly
/// [`patch_visibility_coding`].
pub(crate) fn patch_visibility_coding_error(
    tracks_meta: &serde_json::Value,
    flagged: bool,
    version: u32,
) -> Option<String> {
    let value = tracks_meta.get("patch_visibility_coding");
    let gate = crate::PATCH_SURFACE_FORMAT_VERSION;
    if version < gate {
        return value.map(|_| {
            format!(
                "version {version} .sfmr file must not carry tracks/metadata.json's \
                 patch_visibility_coding (introduced in version {gate})"
            )
        });
    }
    if !flagged {
        return value.map(|_| {
            "tracks/metadata.json's patch_visibility_coding is present, and \
             points3d/metadata.json does not set has_patch_surface"
                .to_string()
        });
    }
    coding_error(
        "tracks/metadata.json",
        "patch_visibility_coding",
        value,
        &patch_visibility_coding(),
    )
}

/// `h(code)` for every code, indexed by `code as u8`; the excluded code's slot
/// holds `NaN` and is never handed out.
const HEIGHTS: [f32; 256] = {
    let mut table = [f32::NAN; 256];
    let mut code: i32 = -127;
    while code <= 127 {
        let magnitude = if code < 0 { -code } else { code };
        // The integer product is exact; the one division rounds once.
        table[(code as i8) as u8 as usize] =
            (code * (CURVE_OFFSET + magnitude)) as f32 / CURVE_DENOMINATOR as f32;
        code += 1;
    }
    table
};

/// The height a code stands for, in half-extents along the patch frame's
/// normal, or `None` for [`PATCH_HEIGHT_EXCLUDED`].
///
/// `h(code) = code · (32 + |code|) / 20193`, read from a 256-entry table of the
/// formula in `f32`. `h(0) = 0` and `h(±127) = ±1`; the step between
/// neighbouring codes is `(33 + 2|code|) / 20193` half-extents, from the
/// smaller code's magnitude.
///
/// ```
/// use sfmtool_sfmr_format::{decode_patch_height, PATCH_HEIGHT_EXCLUDED};
/// assert_eq!(decode_patch_height(0), Some(0.0));
/// assert_eq!(decode_patch_height(127), Some(1.0));
/// assert_eq!(decode_patch_height(PATCH_HEIGHT_EXCLUDED), None);
/// ```
pub fn decode_patch_height(code: i8) -> Option<f32> {
    (code != PATCH_HEIGHT_EXCLUDED).then(|| HEIGHTS[code as u8 as usize])
}

/// The code a writer stores for a height `h` in half-extents: the nearest
/// code on the curve, a tie going to the smaller magnitude.
///
/// The midpoint between `h(k)` and `h(k + 1)`, `k ≥ 0`, is
/// `(2k² + 66k + 33) / 40386`, so the magnitude of the code is the number of
/// `k` in `0 … 126` with `2k² + 66k + 33 < 40386 · |h|`, and its sign is the
/// sign of `h` (`−0` gives `0`). The midpoints' numerators are exact integers;
/// the product `40386 · |h|` is taken in `f64`, so for a height within an ulp
/// of a midpoint the code can be the neighbour of the one exact arithmetic
/// would give, and it is the same code on every platform.
///
/// A height that is not finite, or whose magnitude is above `1`, cannot be
/// stored, and is refused with a message naming it.
///
/// ```
/// use sfmtool_sfmr_format::encode_patch_height;
/// assert_eq!(encode_patch_height(0.0), Ok(0));
/// assert_eq!(encode_patch_height(-1.0), Ok(-127));
/// assert!(encode_patch_height(1.5).is_err());
/// ```
pub fn encode_patch_height(h: f64) -> Result<i8, String> {
    if !h.is_finite() || h.abs() > 1.0 {
        return Err(format!(
            "a patch height is stored in half-extents from -1 to 1, and {h} is not"
        ));
    }
    let scaled = 40386.0 * h.abs();
    let magnitude = (0..127i32)
        .filter(|&k| f64::from(2 * k * k + 66 * k + 33) < scaled)
        .count() as i8;
    Ok(if h < 0.0 { -magnitude } else { magnitude })
}

/// Bytes per row of the visibility bits at resolution `r`: `⌈r² / 8⌉`, or
/// `None` where `r²` does not fit a `usize`.
pub fn visibility_row_bytes(resolution: usize) -> Option<usize> {
    resolution
        .checked_mul(resolution)
        .map(|texels| texels.div_ceil(8))
}

/// Pack one observation's visibility bits, one per texel in texel order
/// `i = y · R + x`: bit `i` is bit `i mod 8` of byte `⌊i / 8⌋`, bit 0 the least
/// significant, and the bits after the last texel are `0`.
pub fn pack_visibility_bits(bits: &[bool]) -> Vec<u8> {
    let mut row = vec![0u8; bits.len().div_ceil(8)];
    for (i, &bit) in bits.iter().enumerate() {
        if bit {
            row[i / 8] |= 1 << (i % 8);
        }
    }
    row
}

/// The `texel_count` visibility bits of one packed row, in texel order; the
/// padding bits are not read. A row shorter than the bits it should hold
/// reads as `false` past its end.
pub fn unpack_visibility_bits(row: &[u8], texel_count: usize) -> Vec<bool> {
    (0..texel_count)
        .map(|i| row.get(i / 8).is_some_and(|byte| byte >> (i % 8) & 1 == 1))
        .collect()
}

/// Whether a point has a patch surface: its patch frame row stores a patch (a
/// non-zero `u`, [`crate::patch_frame_is_stored`]) and `u × v` gives a normal
/// ([`crate::patch_normal`]). A **point with no patch surface**, one that
/// stores no patch or whose patch frame is degenerate, is unmeasured and
/// stores zero rows in the height and visibility arrays. The one definition
/// the validation and [`PatchSurfaceColumns::default_rows`] read.
pub fn point_has_patch_surface(u: [f32; 3], v: [f32; 3]) -> bool {
    crate::patch_frame_is_stored(u) && crate::patch_normal(u, v).is_some()
}

/// [`point_has_patch_surface`] for every point of a `(N, 3)` patch frame,
/// `u` and `v` row-major; `None` where either does not hold `3 · N` values for
/// the same `N`.
pub fn points_with_a_patch_surface(u: &[f32], v: &[f32]) -> Option<Vec<bool>> {
    (u.len() == v.len() && u.len().is_multiple_of(3)).then(|| {
        u.as_chunks::<3>()
            .0
            .iter()
            .zip(v.as_chunks::<3>().0)
            .map(|(&u, &v)| point_has_patch_surface(u, v))
            .collect()
    })
}

/// The **default row** of the visibility bits of an observation of a point
/// with a patch surface whose height row is `heights_row` (`R²` codes in
/// texel order): `1` at every included texel, `0` at every excluded texel
/// and in the padding, packed as [`pack_visibility_bits`] packs. For a height
/// row with no excluded texel, as the default height row of an unmeasured
/// point is, every texel's bit is `1`, which is the row every observation of
/// an unmeasured point with a patch surface stores. An observation of a point
/// with no patch surface stores the zero row instead.
pub fn default_visibility_row(heights_row: &[i8]) -> Vec<u8> {
    let mut row = vec![0u8; heights_row.len().div_ceil(8)];
    for (i, &code) in heights_row.iter().enumerate() {
        if code != PATCH_HEIGHT_EXCLUDED {
            row[i / 8] |= 1 << (i % 8);
        }
    }
    row
}

/// The **centre texels** of an `r × r` grid, as `(y, x)`: the four texels
/// around the patch centre at an even `r` (rows and columns `r/2 − 1` and
/// `r/2`), and the middle texel at an odd `r`. Empty for `r = 0`.
pub fn centre_texels(resolution: usize) -> Vec<(usize, usize)> {
    match resolution {
        0 => Vec::new(),
        r if r % 2 == 1 => vec![(r / 2, r / 2)],
        r => {
            let (a, b) = (r / 2 - 1, r / 2);
            vec![(a, a), (a, b), (b, a), (b, b)]
        }
    }
}

/// A file's patch surface: the per-point height field, the per-observation
/// visibility bits and the per-point status, which a file holds together or
/// not at all, so one value holds the three and
/// [`crate::SfmrData::patch_surface`] is `None` for a file without them.
///
/// A writer stores the three arrays as it is handed them, including a value
/// whose every point is unmeasured, and refuses a value that breaks a rule of
/// the format; [`Self::default_rows`] gives one that keeps every rule.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchSurfaceColumns {
    /// `R`, the texel grid's edge: `points3d/metadata.json`'s
    /// `patch_surface_resolution`, which equals `patch_bitmap_resolution`
    /// where the file stores bitmaps. At least `1`.
    pub resolution: usize,
    /// `(N, R, R)` per point, one code per texel, row `y` and column `x`:
    /// [`PATCH_HEIGHT_EXCLUDED`] or a height code ([`decode_patch_height`]).
    /// On disk `points3d/patch_height_codes_y_x.{N}.{R}.{R}.int8.zst`.
    pub height_codes_y_x: Array3<i8>,
    /// `(M, B)` per observation, `B = ⌈R² / 8⌉`: its visibility bits, packed
    /// ([`pack_visibility_bits`]), parallel to the other per-observation
    /// columns. On disk `tracks/patch_visibility_y_x_bits.{M}.{B}.uint8.zst`.
    pub visibility_y_x_bits: Array2<u8>,
    /// `(N,)` per point, its [`PatchSurfaceStatus`] code. On disk
    /// `points3d/patch_surface_status.{N}.uint8.zst`.
    pub status: Array1<u8>,
}

impl PatchSurfaceColumns {
    /// The status of point `p`, or `None` where `p` is past the column or its
    /// code is not one the format defines.
    pub fn status_of(&self, p: usize) -> Option<PatchSurfaceStatus> {
        self.status
            .get(p)
            .copied()
            .and_then(PatchSurfaceStatus::from_code)
    }

    /// The patch surface at resolution `r` whose every point is unmeasured,
    /// one height row and one status per entry of `has_patch`
    /// ([`point_has_patch_surface`] of each point) and one visibility row per
    /// entry of `point_indexes` (the point of each observation): a point with
    /// a patch surface has every texel included at height `0`, which is the
    /// default for a finite point and a point at infinity alike, and each of
    /// its observations every bit `1`; a point with no patch surface, and its
    /// observations, zero rows. A file whose every point is unmeasured means
    /// what a file without the patch surface means.
    ///
    /// `None` where `r` is `0`, an observation names a point past
    /// `has_patch`, or a size (`r²`, `N · r²`, `M · ⌈r² / 8⌉`) does not fit a
    /// `usize`.
    pub fn default_rows(
        resolution: usize,
        has_patch: &[bool],
        point_indexes: &[u32],
    ) -> Option<Self> {
        if resolution == 0 {
            return None;
        }
        let texels = resolution.checked_mul(resolution)?;
        let row_bytes = visibility_row_bytes(resolution)?;
        texels.checked_mul(has_patch.len())?;
        row_bytes.checked_mul(point_indexes.len())?;
        if point_indexes.iter().any(|&p| p as usize >= has_patch.len()) {
            return None;
        }
        // Every texel's bit, the padding bits after them `0`.
        let full: Vec<u8> = (0..row_bytes)
            .map(|b| {
                let bits = (texels - 8 * b).min(8);
                (0xFFu16 >> (8 - bits)) as u8
            })
            .collect();
        // Every height row is zero: included at height `0` for a point with a
        // patch surface, and the zero row a point with none stores.
        let heights = Array3::zeros((has_patch.len(), resolution, resolution));
        let visibility_y_x_bits =
            Array2::from_shape_fn((point_indexes.len(), row_bytes), |(j, b)| {
                if has_patch[point_indexes[j] as usize] {
                    full[b]
                } else {
                    0
                }
            });
        Some(Self {
            resolution,
            height_codes_y_x: heights,
            visibility_y_x_bits,
            status: Array1::from_elem(has_patch.len(), PatchSurfaceStatus::Unmeasured.code()),
        })
    }
}

/// What `points3d/metadata.json` says about the patch surface: its
/// `has_patch_surface` flag and its `patch_surface_resolution`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PatchSurfaceKeys {
    /// `has_patch_surface`, `false` where the key is missing.
    pub(crate) flagged: bool,
    /// `patch_surface_resolution`, `Some` exactly where `flagged`.
    pub(crate) resolution: Option<usize>,
}

/// The patch surface keys of `points3d_meta` in a file of `version`, or why
/// they are refused.
///
/// A file before [`crate::PATCH_SURFACE_FORMAT_VERSION`] carries none of the
/// keys, since no writer of those versions wrote them. From that version, a
/// missing flag is `false` and a missing resolution `null`; with the flag
/// `true` the resolution is a positive integer; with it `false` the
/// resolution is `null` and the legend and the coding are absent. With the
/// flag `true`, the legend is read where the status codes are
/// ([`read_patch_surface_status_legend`]) and the coding is checked by
/// [`patch_height_coding_error`], so a file whose legend or coding is refused
/// is still one that holds a patch surface.
pub(crate) fn patch_surface_keys(
    points3d_meta: &serde_json::Value,
    version: u32,
) -> Result<PatchSurfaceKeys, String> {
    let gate = crate::PATCH_SURFACE_FORMAT_VERSION;
    let flag = points3d_meta.get("has_patch_surface");
    let resolution = points3d_meta.get("patch_surface_resolution");
    let legend = points3d_meta.get("patch_surface_status_names");
    let coding = points3d_meta.get("patch_height_coding");
    if version < gate {
        if let Some(key) = [
            ("has_patch_surface", flag),
            ("patch_surface_resolution", resolution),
            ("patch_surface_status_names", legend),
            ("patch_height_coding", coding),
        ]
        .into_iter()
        .find_map(|(key, value)| value.map(|_| key))
        {
            return Err(format!(
                "version {version} .sfmr file must not carry points3d/metadata.json's {key} \
                 (introduced in version {gate})"
            ));
        }
        return Ok(PatchSurfaceKeys {
            flagged: false,
            resolution: None,
        });
    }
    let flagged = match flag {
        None => false,
        Some(value) => value.as_bool().ok_or_else(|| {
            format!("points3d/metadata.json's has_patch_surface is {value}, not a boolean")
        })?,
    };
    let resolution = resolution.filter(|v| !v.is_null());
    if !flagged {
        if let Some(value) = resolution {
            return Err(format!(
                "points3d/metadata.json's patch_surface_resolution is {value} without \
                 has_patch_surface, and is null there"
            ));
        }
        if let Some(key) = [
            ("patch_surface_status_names", legend),
            ("patch_height_coding", coding),
        ]
        .into_iter()
        .find_map(|(key, value)| value.map(|_| key))
        {
            return Err(format!(
                "points3d/metadata.json's {key} is present, and points3d/metadata.json does \
                 not set has_patch_surface"
            ));
        }
        return Ok(PatchSurfaceKeys {
            flagged,
            resolution: None,
        });
    }
    let r = resolution
        .and_then(|v| v.as_u64())
        .filter(|&r| r > 0)
        .and_then(|r| usize::try_from(r).ok())
        .filter(|&r| visibility_row_bytes(r).is_some())
        .ok_or_else(|| {
            format!(
                "points3d/metadata.json sets has_patch_surface, and its patch_surface_resolution \
                 is {}, not a positive integer",
                resolution.map_or("missing".to_string(), |v| v.to_string())
            )
        })?;
    Ok(PatchSurfaceKeys {
        flagged,
        resolution: Some(r),
    })
}

/// Why the patch surface entries of an archive are refused, or `None` where
/// they are the ones `keys` calls for.
///
/// `names` is every entry name in the archive. With the flag set the file
/// holds exactly `points3d/patch_height_codes_y_x.{N}.{R}.{R}.int8.zst`,
/// `points3d/patch_surface_status.{N}.uint8.zst` and
/// `tracks/patch_visibility_y_x_bits.{M}.{B}.uint8.zst`, `R` the resolution
/// key and `B = ⌈R² / 8⌉`; without it, no entry of any of the three names.
/// The reader and the verifier both ask this. `version` names the version in
/// the message for a file older than the patch surface.
pub(crate) fn patch_surface_entries_error<'a>(
    keys: PatchSurfaceKeys,
    version: u32,
    point_count: usize,
    observation_count: usize,
    names: impl IntoIterator<Item = &'a str>,
) -> Option<String> {
    let names: Vec<&str> = names.into_iter().collect();
    let found = |prefix: &str| -> Vec<&str> {
        names
            .iter()
            .copied()
            .filter(|n| n.starts_with(prefix))
            .collect()
    };
    let heights = found(HEIGHT_CODES_PREFIX);
    let status = found(STATUS_PREFIX);
    let visibility = found(VISIBILITY_PREFIX);
    let gate = crate::PATCH_SURFACE_FORMAT_VERSION;
    let Some(r) = keys.resolution else {
        return heights
            .iter()
            .chain(&status)
            .chain(&visibility)
            .next()
            .map(|entry| {
                if version < gate {
                    format!(
                        "version {version} .sfmr file must not carry {entry} (introduced in \
                     version {gate})"
                    )
                } else {
                    format!(
                        "{entry} is present, and points3d/metadata.json does not set \
                     has_patch_surface"
                    )
                }
            });
    };
    let expected_heights = crate::entries::points3d_patch_height_codes_y_x(point_count, r);
    let row_bytes = visibility_row_bytes(r).unwrap_or(0);
    let expected_visibility =
        crate::entries::tracks_patch_visibility_y_x_bits(observation_count, row_bytes);
    if let Some(other) = heights.iter().find(|n| **n != expected_heights) {
        return Some(format!(
            "{other} does not match the {point_count} points and the patch_surface_resolution \
             {r}, which a file stores as {expected_heights}"
        ));
    }
    let expected_status = crate::entries::points3d_patch_surface_status(point_count);
    if let Some(other) = status.iter().find(|n| **n != expected_status) {
        return Some(format!(
            "{other} does not match the {point_count} points, which a file stores as \
             {expected_status}"
        ));
    }
    if let Some(other) = visibility.iter().find(|n| **n != expected_visibility) {
        return Some(format!(
            "{other} does not match the {observation_count} observations and the \
             {row_bytes} bytes a row of {r} × {r} bits takes, which a file stores as \
             {expected_visibility}"
        ));
    }
    for (expected, present) in [
        (&expected_heights, !heights.is_empty()),
        (&expected_status, !status.is_empty()),
        (&expected_visibility, !visibility.is_empty()),
    ] {
        if !present {
            return Some(format!(
                "points3d/metadata.json sets has_patch_surface, and the file holds no {expected}"
            ));
        }
    }
    None
}

/// What [`validate_patch_surface`] reads beside the patch surface: the
/// columns of the file, or the in-memory reconstruction, it belongs to.
#[derive(Debug, Clone, Copy)]
pub struct PatchSurfaceContext<'a> {
    /// Each point's `w`.
    pub w: &'a [f64],
    /// The `(N, 3)` row-major patch frame `u` and `v`, or `None` without the
    /// patch frame (which a presence rule refuses beside a patch surface).
    pub frame: Option<(&'a [f32], &'a [f32])>,
    /// The point each observation belongs to.
    pub point_indexes: &'a [u32],
    /// The patch bitmaps' `R`, where the file stores bitmaps.
    pub bitmap_resolution: Option<usize>,
}

/// Check a patch surface against the rules of the format, or say which one it
/// breaks first.
///
/// The arrays are `(N, R, R)`, `(M, ⌈R² / 8⌉)` and `(N,)` with `R ≥ 1`; `R`
/// is the bitmaps' `R` where the file stores bitmaps; every status is a code
/// [`PatchSurfaceStatus`] defines; no visibility bit is `1` at an excluded
/// texel of its point, and no padding bit is `1`; a point with no patch
/// surface ([`point_has_patch_surface`]) is unmeasured, and it and its
/// observations store zero rows; an unmeasured point with a patch surface
/// stores the default rows, every code `0` and every bit of its observations
/// `1`; a point with a patch surface that has an included texel has an
/// included centre texel ([`centre_texels`]); and a point at infinity holds no
/// code but `0` and [`PATCH_HEIGHT_EXCLUDED`]. The writer, the reader and the
/// verifier all route through this, and so does the in-memory reconstruction
/// of `sfmtool-core` wherever a caller hands it a patch surface.
pub fn validate_patch_surface(
    surface: &PatchSurfaceColumns,
    context: &PatchSurfaceContext<'_>,
) -> Result<(), String> {
    let r = surface.resolution;
    let point_count = context.w.len();
    let observation_count = context.point_indexes.len();
    let row_bytes = visibility_row_bytes(r)
        .filter(|_| r > 0)
        .ok_or_else(|| format!("the patch surface's resolution is {r}, not a positive integer"))?;
    if surface.height_codes_y_x.shape() != [point_count, r, r] {
        return Err(format!(
            "points3d/patch_height_codes_y_x has shape {:?}, not [{point_count}, {r}, {r}]",
            surface.height_codes_y_x.shape()
        ));
    }
    if surface.visibility_y_x_bits.shape() != [observation_count, row_bytes] {
        return Err(format!(
            "tracks/patch_visibility_y_x_bits has shape {:?}, not [{observation_count}, \
             {row_bytes}]",
            surface.visibility_y_x_bits.shape()
        ));
    }
    if surface.status.len() != point_count {
        return Err(format!(
            "points3d/patch_surface_status has shape [{}], not [{point_count}]",
            surface.status.len()
        ));
    }
    let status: Vec<PatchSurfaceStatus> = surface
        .status
        .iter()
        .enumerate()
        .map(|(p, &code)| {
            PatchSurfaceStatus::from_code(code).ok_or_else(|| {
                format!(
                    "points3d/patch_surface_status point {p} is {code}, not 0 (unmeasured) or \
                     1 (measured)"
                )
            })
        })
        .collect::<Result<_, _>>()?;
    if let Some(bitmap_r) = context.bitmap_resolution {
        if bitmap_r != r {
            return Err(format!(
                "patch_surface_resolution {r} differs from patch_bitmap_resolution {bitmap_r}, \
                 and the bitmap and the height field share one texel grid"
            ));
        }
    }
    let texels = r * r;
    let heights = surface.height_codes_y_x.as_standard_layout();
    let heights = heights.as_slice().expect("standard layout");
    let row_of = |p: usize| &heights[p * texels..(p + 1) * texels];
    // Whether each point has a patch surface; without the frame (which a
    // presence rule refuses beside a patch surface) none has.
    let patched: Vec<bool> = match context.frame {
        Some((u, v)) => points_with_a_patch_surface(u, v)
            .filter(|p| p.len() == point_count)
            .ok_or_else(|| {
                format!("the patch frame does not hold {point_count} rows of u and v")
            })?,
        None => vec![false; point_count],
    };

    for (p, &w) in context.w.iter().enumerate() {
        let row = row_of(p);
        if w == 0.0 {
            if let Some(i) = row
                .iter()
                .position(|&c| c != 0 && c != PATCH_HEIGHT_EXCLUDED)
            {
                return Err(format!(
                    "points3d/patch_height_codes_y_x point {p} is at infinity and holds {} at texel \
                     ({}, {}); a point at infinity holds only 0 and {PATCH_HEIGHT_EXCLUDED}",
                    row[i],
                    i / r,
                    i % r
                ));
            }
        }
        let has_patch = patched[p];
        let measured = status[p] == PatchSurfaceStatus::Measured;
        if measured && !has_patch {
            return Err(format!(
                "points3d/patch_surface_status point {p} is measured and the point has no patch \
                 surface (a zero u or a degenerate patch frame); such a point is unmeasured"
            ));
        }
        if has_patch && !measured {
            if let Some(i) = row.iter().position(|&c| c != 0) {
                return Err(format!(
                    "points3d/patch_height_codes_y_x point {p} is unmeasured and holds {} at texel \
                     ({}, {}); an unmeasured point stores the default row, every code 0",
                    row[i],
                    i / r,
                    i % r
                ));
            }
        }
        if !has_patch {
            if let Some(i) = row.iter().position(|&c| c != 0) {
                return Err(format!(
                    "points3d/patch_height_codes_y_x point {p} has no patch surface (a zero u or \
                     a degenerate patch frame) and holds {} at texel ({}, {}); such a point \
                     stores a zero row",
                    row[i],
                    i / r,
                    i % r
                ));
            }
        }
        let included = |&(y, x): &(usize, usize)| row[y * r + x] != PATCH_HEIGHT_EXCLUDED;
        if has_patch
            && row.iter().any(|&c| c != PATCH_HEIGHT_EXCLUDED)
            && !centre_texels(r).iter().any(included)
        {
            return Err(format!(
                "points3d/patch_height_codes_y_x point {p} has included texels and no included \
                 centre texel, so the point would not lie on its surface"
            ));
        }
    }

    let bits = surface.visibility_y_x_bits.as_standard_layout();
    let bits = bits.as_slice().expect("standard layout");
    for (j, &p) in context.point_indexes.iter().enumerate() {
        let row = &bits[j * row_bytes..(j + 1) * row_bytes];
        let p = p as usize;
        if p >= point_count {
            return Err(format!(
                "observation {j} names point {p}, past the {point_count} points"
            ));
        }
        let point_row = row_of(p);
        if patched[p] && status[p] == PatchSurfaceStatus::Unmeasured {
            if let Some(i) = (0..texels).find(|&i| row[i / 8] >> (i % 8) & 1 == 0) {
                return Err(format!(
                    "tracks/patch_visibility_y_x_bits row {j} is 0 at texel ({}, {}), and point \
                     {p} is unmeasured; an observation of an unmeasured point stores the \
                     default row, every bit 1",
                    i / r,
                    i % r
                ));
            }
        }
        for (b, &byte) in row.iter().enumerate() {
            if byte == 0 {
                continue;
            }
            for bit in 0..8 {
                if byte >> bit & 1 == 0 {
                    continue;
                }
                let i = b * 8 + bit;
                if i >= texels {
                    return Err(format!(
                        "tracks/patch_visibility_y_x_bits row {j} sets padding bit {i}, past \
                         the {texels} texels; padding bits are 0"
                    ));
                }
                if !patched[p] {
                    return Err(format!(
                        "tracks/patch_visibility_y_x_bits row {j} is 1 at texel ({}, {}), and \
                         point {p} has no patch surface (a zero u or a degenerate patch frame); \
                         an observation of such a point stores a zero row",
                        i / r,
                        i % r
                    ));
                }
                if point_row[i] == PATCH_HEIGHT_EXCLUDED {
                    return Err(format!(
                        "tracks/patch_visibility_y_x_bits row {j} is 1 at texel ({}, {}), \
                         which point {p} excludes; an excluded texel's bit is 0",
                        i / r,
                        i % r
                    ));
                }
            }
        }
    }
    Ok(())
}
