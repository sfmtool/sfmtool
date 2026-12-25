// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! [`Gamma`], the transfer function between an image's stored values and
//! light, and the 2 x 2 average in linear light that makes a pyramid's
//! levels. Why the average is taken in linear light, and how its result is
//! rounded, are in `specs/core/camera/image-warping.md` § "Averaging in
//! linear light".

use std::fmt;
use std::sync::LazyLock;

use sfmtool_sfmr_format::colour_srgb_decode;

/// The transfer function between an image's stored values and light, through
/// which a pyramid's reduced levels are averaged: a level's pixel is the mean
/// light of the four pixels under it, stored again.
///
/// It is sRGB ([`Gamma::SRGB`]) or a power law ([`Gamma::power`]), under
/// which a stored value `v` of `0 ..= 1` is the light `v^g`. It is written
/// `sRGB` or as the power's number, `2.2`: so in the `gamma` key of a
/// workspace's `mipmap_options`, as JSON a string or a number, in a mip level
/// file's name and in its record.
///
/// ```
/// use sfmtool_core::camera::image::{Gamma, ImageU8};
///
/// // Half black and half white is half the light, stored as sRGB 188.
/// let checker = ImageU8::new(2, 2, 1, vec![0, 255, 255, 0]).unwrap();
/// assert_eq!(checker.downsample_2x(Gamma::SRGB).unwrap().data(), &[188]);
/// let linear = Gamma::power(1.0).unwrap();
/// assert_eq!(checker.downsample_2x(linear).unwrap().data(), &[128]);
/// assert_eq!(Gamma::power(2.2).unwrap().to_string(), "2.2");
/// assert_eq!(Gamma::power(0.45), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "serde_json::Value", into = "serde_json::Value")]
pub struct Gamma(Transfer);

/// Every power is finite, so equality is reflexive.
impl Eq for Gamma {}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Transfer {
    Srgb,
    /// The power, in [`Gamma::MIN_POWER`]` ..= `[`Gamma::MAX_POWER`].
    Power(f64),
}

impl Gamma {
    /// The piecewise sRGB transfer function of IEC 61966-2-1, a photograph's
    /// unless its workspace says otherwise.
    pub const SRGB: Self = Self(Transfer::Srgb);

    /// The smallest power, 1: the stored values are light, so their mean is
    /// taken as they are. No image is stored through a smaller one, and a
    /// value below 1 is most likely the inverse, `1 / 2.2`.
    pub const MIN_POWER: f64 = 1.0;

    /// The largest power, 3. The largest a video or display standard names is
    /// 2.8 (ITU-R BT.470 for 625-line systems).
    pub const MAX_POWER: f64 = 3.0;

    /// The power law `light = stored^power`; `None` unless `power` is
    /// [`Self::MIN_POWER`] to [`Self::MAX_POWER`].
    pub fn power(power: f64) -> Option<Self> {
        (Self::MIN_POWER..=Self::MAX_POWER)
            .contains(&power)
            .then_some(Self(Transfer::Power(power)))
    }

    /// The power of a power law, `None` for sRGB.
    pub fn as_power(&self) -> Option<f64> {
        match self.0 {
            Transfer::Srgb => None,
            Transfer::Power(power) => Some(power),
        }
    }

    /// The gamma `text` is the written form of, as [`fmt::Display`] writes
    /// it; `None` for any other text, another spelling of a number (`2.20`)
    /// included.
    pub(crate) fn from_written(text: &str) -> Option<Self> {
        let gamma = if text == SRGB_NAME {
            Self::SRGB
        } else {
            Self::power(text.parse().ok()?)?
        };
        (gamma.to_string() == text).then_some(gamma)
    }

    /// The light a stored `value` of `0 ..= 255` is, in `0 ..= 1`, for a
    /// stored value and for a real number between two.
    fn decode(&self, value: f32) -> f32 {
        match self.0 {
            Transfer::Srgb => colour_srgb_decode(value),
            Transfer::Power(power) => (f64::from(value) / 255.0).powf(power) as f32,
        }
    }

    /// The 2 x 2 average through this gamma.
    pub(crate) fn box_filter(&self) -> BoxFilter {
        static SRGB: LazyLock<LinearTables> = LazyLock::new(|| LinearTables::new(Gamma::SRGB));
        BoxFilter(match self.0 {
            Transfer::Srgb => Average::Srgb(&SRGB),
            Transfer::Power(1.0) => Average::AsStored,
            Transfer::Power(_) => Average::Power(Box::new(LinearTables::new(*self))),
        })
    }
}

/// How sRGB is written.
const SRGB_NAME: &str = "sRGB";

/// `sRGB`, or the power as the shortest decimal that reads back to it, with
/// no trailing `.0`: one spelling for each gamma.
impl fmt::Display for Gamma {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Transfer::Srgb => f.write_str(SRGB_NAME),
            Transfer::Power(power) => write!(f, "{power}"),
        }
    }
}

/// The JSON string `"sRGB"`, or the power as a JSON number.
impl From<Gamma> for serde_json::Value {
    fn from(gamma: Gamma) -> Self {
        match gamma.0 {
            Transfer::Srgb => SRGB_NAME.into(),
            Transfer::Power(power) => power.into(),
        }
    }
}

/// Why a JSON value is no gamma, quoting it: `is 0.45; it must be "sRGB" or a
/// number from 1 to 3`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvalidGamma(String);

impl fmt::Display for InvalidGamma {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "is {}; it must be \"{SRGB_NAME}\" or a number from {} to {}",
            self.0,
            Gamma::MIN_POWER,
            Gamma::MAX_POWER
        )
    }
}

impl std::error::Error for InvalidGamma {}

/// The gamma of the string `"sRGB"` or of a number from
/// [`Gamma::MIN_POWER`] to [`Gamma::MAX_POWER`], written in any way JSON
/// allows (`2` and `2.0` are one gamma).
impl TryFrom<serde_json::Value> for Gamma {
    type Error = InvalidGamma;

    fn try_from(value: serde_json::Value) -> Result<Self, InvalidGamma> {
        match &value {
            serde_json::Value::String(name) if name == SRGB_NAME => Some(Self::SRGB),
            serde_json::Value::Number(number) => number.as_f64().and_then(Self::power),
            _ => None,
        }
        .ok_or_else(|| InvalidGamma(value.to_string()))
    }
}

/// The 2 x 2 average of a pyramid's levels through one [`Gamma`], with its
/// tables: what every maker of a level reduces its rows with.
pub(crate) struct BoxFilter(Average);

enum Average {
    /// The rounded mean of the stored values.
    AsStored,
    Srgb(&'static LinearTables),
    Power(Box<LinearTables>),
}

impl BoxFilter {
    /// Write to `out`, pixels of `channels` interleaved values, the average
    /// of each 2 x 2 block of the rows `row0` and `row1`, which hold at least
    /// two pixels for each pixel of `out`; a pixel past them is not read.
    ///
    /// The fourth of 4 channels is alpha, a coverage and not light, so it is
    /// averaged as stored; every other channel is light.
    pub(crate) fn reduce_row(&self, row0: &[u8], row1: &[u8], channels: usize, out: &mut [u8]) {
        match &self.0 {
            Average::AsStored => reduce(row0, row1, channels, out, |_, v| mean_as_stored(v)),
            Average::Srgb(tables) => tables.reduce_row(row0, row1, channels, out),
            Average::Power(tables) => tables.reduce_row(row0, row1, channels, out),
        }
    }
}

/// The mean of four stored values, an exact half rounded up.
#[inline(always)]
fn mean_as_stored(v: [u8; 4]) -> u8 {
    ((u16::from(v[0]) + u16::from(v[1]) + u16::from(v[2]) + u16::from(v[3]) + 2) / 4) as u8
}

/// Reduce two rows with `mean`, called with the channel and its four values.
#[inline(always)]
fn reduce(
    row0: &[u8],
    row1: &[u8],
    channels: usize,
    out: &mut [u8],
    mean: impl Fn(usize, [u8; 4]) -> u8,
) {
    // A constant channel count lets the compiler unroll the inner loop.
    match channels {
        0 => {}
        1 => reduce_channels(row0, row1, 1, out, mean),
        3 => reduce_channels(row0, row1, 3, out, mean),
        4 => reduce_channels(row0, row1, 4, out, mean),
        c => reduce_channels(row0, row1, c, out, mean),
    }
}

#[inline(always)]
fn reduce_channels(
    row0: &[u8],
    row1: &[u8],
    c: usize,
    out: &mut [u8],
    mean: impl Fn(usize, [u8; 4]) -> u8,
) {
    let blocks = row0.chunks_exact(2 * c).zip(row1.chunks_exact(2 * c));
    for (pixel, (top, bottom)) in out.chunks_exact_mut(c).zip(blocks) {
        for ch in 0..c {
            pixel[ch] = mean(ch, [top[ch], top[c + ch], bottom[ch], bottom[c + ch]]);
        }
    }
}

/// The bits of an `f64` below the first 8 of its mantissa: a **bucket** is
/// the floats equal but for these.
const BUCKET_SHIFT: u32 = f64::MANTISSA_DIGITS - 1 - 8;

/// The tables of the average in linear light, for sums of the light of four
/// stored values, which run from 0 to 4.
///
/// The sum is exact, so it does not depend on the order of the four and a
/// photograph turned or mirrored has its levels turned or mirrored: a light
/// is an `f32`'s value of at least `255^-3`, above `2^-24`, or 0, so a sum
/// is a multiple of `2^-47` up to 4, within the 53 bits of an `f64` and not
/// within the 24 of an `f32`.
struct LinearTables {
    /// The light of each stored value.
    light: [f64; 256],
    /// `next[code]`: the smallest sum stored as more than `code`, four times
    /// the light of `code + 1/2`; infinite for 255.
    next: [f64; 256],
    /// The bucket of `codes[0]`, the one before the smallest nonzero light's.
    first_bucket: u64,
    /// The code of the smallest sum of each bucket up to 4's. The first
    /// bucket's is 0, and a sum of 0 is looked up there.
    ///
    /// A bucket is at most 1/256 of its values wide, and two values of
    /// `next` in a row are at least 1/255 of the smaller apart for a power of
    /// 1 or more and for sRGB, so a bucket holds at most one of them and a
    /// sum's code is its bucket's or the one after it.
    codes: Vec<u8>,
}

impl LinearTables {
    fn new(gamma: Gamma) -> Self {
        let light: [f64; 256] = std::array::from_fn(|v| f64::from(gamma.decode(v as f32)));
        let next: [f64; 256] = std::array::from_fn(|code| match code {
            255 => f64::INFINITY,
            _ => 4.0 * f64::from(gamma.decode(code as f32 + 0.5)),
        });
        let first_bucket = (light[1].to_bits() >> BUCKET_SHIFT) - 1;
        let last_bucket = (4.0 * light[255]).to_bits() >> BUCKET_SHIFT;
        let mut code = 0u8;
        let codes = (first_bucket..=last_bucket)
            .map(|bucket| {
                if bucket > first_bucket {
                    let smallest = f64::from_bits(bucket << BUCKET_SHIFT);
                    while smallest >= next[usize::from(code)] {
                        code += 1;
                    }
                }
                code
            })
            .collect();
        Self {
            light,
            next,
            first_bucket,
            codes,
        }
    }

    /// The stored value of the mean light of four, rounded to the nearest
    /// stored value.
    #[inline(always)]
    fn mean(&self, v: [u8; 4]) -> u8 {
        let light = |v: u8| self.light[usize::from(v)];
        let sum = (light(v[0]) + light(v[1])) + (light(v[2]) + light(v[3]));
        let bucket = (sum.to_bits() >> BUCKET_SHIFT).saturating_sub(self.first_bucket);
        let code = self.codes[bucket as usize];
        code + u8::from(sum >= self.next[usize::from(code)])
    }

    fn reduce_row(&self, row0: &[u8], row1: &[u8], channels: usize, out: &mut [u8]) {
        reduce(row0, row1, channels, out, |ch, v| {
            if channels == 4 && ch == 3 {
                mean_as_stored(v)
            } else {
                self.mean(v)
            }
        });
    }
}

#[cfg(test)]
mod tests;
