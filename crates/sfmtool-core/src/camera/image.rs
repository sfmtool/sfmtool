// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Image containers shared across the crate: [`ImageU8`], a packed `u8` image
//! with 1, 3 or 4 interleaved channels, read from and written to image files;
//! [`ImageU8Pyramid`], a stack of
//! successive 2x box-filtered downsamples of one, averaged in linear light
//! through a [`Gamma`]; and [`ImageF32WithGrad`], a
//! float image carrying its per-channel `x` and `y` gradients. The resampling
//! functions in [`remap`](super::remap) read and write them, and the patch,
//! spherical-tile, bench and photograph-cache code hold them.
//! [`area_resize`] is sfmtool's area-average resampler.
//!
//! [`ImageU8::read_rgb`], [`ImageU8::read_rgba`] and [`ImageU8::write`] are
//! sfmtool's one image reader and writer, for Rust and Python alike. Their
//! rules (orientation, bit depth, alpha, formats, JPEG quality), which decoder
//! reads a JPEG and why, and the code that reads and writes through them are
//! in `specs/core/camera/reading-and-writing-images.md`.

pub mod area_resize;
pub mod gamma;
pub mod hdr_to_srgb;
mod regions;

pub use gamma::{Gamma, InvalidGamma};
pub use regions::{PyramidLevel, PyramidRegionsError};

/// The JPEG quality a caller of [`ImageU8::write`] passes when it has no
/// reason to choose another. It is 95, the default of OpenCV's
/// `cv2.imwrite`, so a JPEG keeps the quality OpenCV gives it.
pub const DEFAULT_JPEG_QUALITY: u8 = 95;

/// How [`ImageU8::encode`] and [`ImageU8::write`] encode an image. Only a
/// JPEG reads these fields, though `jpeg_quality` is checked for every
/// format. [`Default`] is quality [`DEFAULT_JPEG_QUALITY`] at
/// [`JpegChroma::Subsampled420`], no restart markers and no APP segment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageEncodeOptions {
    /// JPEG quality, 1 to 100.
    pub jpeg_quality: u8,
    /// Whether a colour JPEG's chroma is subsampled. A grey image has no
    /// chroma, so this does not change its bytes.
    pub jpeg_chroma: JpegChroma,
    /// MCUs between restart markers, or 0 for none.
    pub jpeg_restart_interval_mcus: u16,
    /// `(n, body)` for each APPn segment to write after the JFIF header, `n`
    /// 1 to 15 and `body` at most 65533 bytes.
    pub jpeg_app_segments: Vec<(u8, Vec<u8>)>,
}

impl Default for ImageEncodeOptions {
    fn default() -> Self {
        Self {
            jpeg_quality: DEFAULT_JPEG_QUALITY,
            jpeg_chroma: JpegChroma::default(),
            jpeg_restart_interval_mcus: 0,
            jpeg_app_segments: Vec::new(),
        }
    }
}

impl ImageEncodeOptions {
    /// The default options at `jpeg_quality`.
    pub fn with_jpeg_quality(jpeg_quality: u8) -> Self {
        Self {
            jpeg_quality,
            ..Self::default()
        }
    }
}

/// The chroma sampling of a colour JPEG, in the usual J:a:b notation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum JpegChroma {
    /// 4:2:0: one chroma sample for each 2 x 2 block of pixels, the average
    /// of the block, as libjpeg and so OpenCV write it.
    #[default]
    Subsampled420,
    /// 4:4:4: one chroma sample for each pixel.
    Full444,
}

/// The most pixels an [`ImageU8`] or a
/// [`WarpMap`](crate::camera::WarpMap) has on a side: the samplers address
/// an image's pixels with `i32`s.
pub const MAX_IMAGE_SIDE: u32 = i32::MAX as u32;

/// Why no [`ImageU8`] and no [`WarpMap`](crate::camera::WarpMap) has a size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageSizeError {
    /// The width or the height is 0.
    Empty {
        /// The width, in px.
        width: u32,
        /// The height, in px.
        height: u32,
    },
    /// A side is over [`MAX_IMAGE_SIDE`], or the pixels take more bytes than
    /// one allocation can hold.
    TooLarge {
        /// The width, in px. A tile rig's atlas, whose sides are products,
        /// can be wider or higher than a `u32` holds.
        width: u64,
        /// The height, in px.
        height: u64,
    },
}

impl std::fmt::Display for ImageSizeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty { width, height } => write!(
                f,
                "an image or a warp map must be at least 1 pixel on each side, not {width} x {height}"
            ),
            Self::TooLarge { width, height } => write!(
                f,
                "an image or a warp map must be at most {MAX_IMAGE_SIDE} pixels on each side \
                 and fit in memory, not {width} x {height}"
            ),
        }
    }
}

impl std::error::Error for ImageSizeError {}

/// The bytes of a `width` x `height` image or warp map of `bytes_per_pixel`
/// bytes a pixel, or why there is none: the one check of a size that every
/// constructor of [`ImageU8`] and [`WarpMap`](crate::camera::WarpMap) that
/// takes a width and a height makes. The patch constructors of a map take one
/// resolution and read 0 as 1, so the remaps and samplers read neither type
/// with a side of 0.
pub(crate) fn check_image_size(
    width: u32,
    height: u32,
    bytes_per_pixel: usize,
) -> Result<usize, ImageSizeError> {
    if width == 0 || height == 0 {
        return Err(ImageSizeError::Empty { width, height });
    }
    let too_large = ImageSizeError::TooLarge {
        width: width.into(),
        height: height.into(),
    };
    if width > MAX_IMAGE_SIDE || height > MAX_IMAGE_SIDE {
        return Err(too_large);
    }
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(bytes_per_pixel))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or(too_large)
}

/// A multi-channel image stored as packed u8 values.
///
/// An image is at least 1 pixel and at most [`MAX_IMAGE_SIDE`] on each side
/// and has at least one channel: the constructors refuse any other.
///
/// Supports 1 (gray), 3 (RGB), or 4 (RGBA) channels.
/// Data is stored row-major with channels interleaved:
/// `data[row * width * channels + col * channels + channel]`.
pub struct ImageU8 {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) channels: u32,
    pub(super) data: Vec<u8>,
}

/// Why [`ImageU8::new`] or [`ImageU8::from_channels`] refused its arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageU8Error {
    /// No image has the size.
    Size(ImageSizeError),
    /// `channels` is 0.
    NoChannels,
    /// `data` does not hold one byte per channel of every pixel.
    DataLength {
        /// The image's width, in px.
        width: u32,
        /// The image's height, in px.
        height: u32,
        /// Channels per pixel.
        channels: u32,
        /// How many bytes `data` holds.
        len: usize,
    },
}

impl std::fmt::Display for ImageU8Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Size(e) => e.fmt(f),
            Self::NoChannels => write!(f, "an image must have at least 1 channel, not 0"),
            Self::DataLength {
                width,
                height,
                channels,
                len,
            } => write!(
                f,
                "a {width} x {height} image of {channels} channels holds {width} * {height} * {channels} bytes, but {len} were given"
            ),
        }
    }
}

impl std::error::Error for ImageU8Error {}

impl From<ImageSizeError> for ImageU8Error {
    fn from(e: ImageSizeError) -> Self {
        Self::Size(e)
    }
}

impl ImageU8 {
    /// Create a new image from existing data, row-major with channels
    /// interleaved.
    ///
    /// # Errors
    ///
    /// [`ImageU8Error::Size`] for a side of 0 or a size too large,
    /// [`ImageU8Error::NoChannels`] for 0 channels, and
    /// [`ImageU8Error::DataLength`] unless `data` holds
    /// `width * height * channels` bytes.
    pub fn new(
        width: u32,
        height: u32,
        channels: u32,
        data: Vec<u8>,
    ) -> Result<Self, ImageU8Error> {
        if Self::byte_count(width, height, channels)? != data.len() {
            return Err(ImageU8Error::DataLength {
                width,
                height,
                channels,
                len: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            channels,
            data,
        })
    }

    /// Decode the image file at `path` to 3-channel RGB.
    ///
    /// The EXIF orientation is ignored, as the feature extractors ignore it, so
    /// the pixels line up with the keypoints and with the camera's width and
    /// height. A grey image has its value repeated in the three channels, an
    /// alpha channel is dropped, and a 16-bit image is scaled to 8 bits. The
    /// file's contents, not its extension, choose the decoder. An image with
    /// a side of 0 or over [`MAX_IMAGE_SIDE`] is refused with the error
    /// [`image_dimensions`] gives for its header.
    pub fn read_rgb(path: &std::path::Path) -> Result<Self, ::image::ImageError> {
        let rgb = Self::decode(path)?.into_rgb8();
        Ok(Self::new(rgb.width(), rgb.height(), 3, rgb.into_raw())
            .expect("the image crate holds one byte per channel of every pixel"))
    }

    /// Decode an image file held in memory to 3-channel RGB: the pixels
    /// [`read_rgb`](Self::read_rgb) gives for a file holding `bytes`, read by
    /// the same decoders under the same limits.
    pub fn decode_rgb(bytes: &[u8]) -> Result<Self, ::image::ImageError> {
        let reader =
            ::image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()?;
        let rgb = decode_with_guessed_format(reader)?.into_rgb8();
        Ok(Self::new(rgb.width(), rgb.height(), 3, rgb.into_raw())
            .expect("the image crate holds one byte per channel of every pixel"))
    }

    /// Decode the image file at `path` to 4-channel RGBA.
    ///
    /// The colour channels equal [`read_rgb`](Self::read_rgb)'s, and the EXIF
    /// orientation is ignored in the same way. The alpha is the file's own
    /// where it has one and 255 (opaque) where it has none, so `alpha > 0`
    /// marks pixels with data, as in a reconstruction's stored patch bitmaps.
    pub fn read_rgba(path: &std::path::Path) -> Result<Self, ::image::ImageError> {
        let rgba = Self::decode(path)?.into_rgba8();
        Ok(Self::new(rgba.width(), rgba.height(), 4, rgba.into_raw())
            .expect("the image crate holds one byte per channel of every pixel"))
    }

    /// Decode the file at `path` with the decoder its contents name, not its
    /// extension, so a PNG saved under a `.jpg` name still reads.
    ///
    /// A JPEG is decoded by `decode_jpeg` and every other format by the
    /// `image` crate. Why a JPEG is not decoded by the `image` crate is in
    /// `specs/core/camera/reading-and-writing-images.md` § "Which decoder
    /// reads a JPEG".
    ///
    /// Every decoder refuses an image whose decoded buffer would exceed
    /// [`MAX_DECODED_BYTES`], and an image with a side of 0 or over
    /// [`MAX_IMAGE_SIDE`] is refused with the error [`image_dimensions`]
    /// gives for its header.
    fn decode(path: &std::path::Path) -> Result<::image::DynamicImage, ::image::ImageError> {
        decode_with_guessed_format(::image::ImageReader::open(path)?.with_guessed_format()?)
    }

    /// Encode the image to the file at `path`, in the format the path's
    /// extension names (case does not matter): the bytes
    /// [`encode`](Self::encode) gives for that format and `options`.
    ///
    /// The file is encoded in memory, written to a temporary file beside
    /// `path` and renamed into place, so a failed encode or write leaves
    /// neither a partial file nor a changed old one. Where the rename is
    /// refused because another process holds `path` open (Windows reports
    /// this as permission denied), the bytes are written to `path` directly
    /// instead, as a plain `std::fs::write` would, and a failure part way
    /// through that write can leave a partial file.
    ///
    /// The errors are those of [`encode`](Self::encode),
    /// [`ImageError::Unsupported`](::image::ImageError::Unsupported) for an
    /// extension that names no format the crate encodes, and
    /// [`ImageError::IoError`](::image::ImageError::IoError) when the file
    /// cannot be written.
    pub fn write(
        &self,
        path: &std::path::Path,
        options: &ImageEncodeOptions,
    ) -> Result<(), ::image::ImageError> {
        let format = ::image::ImageFormat::from_path(path)?;
        let bytes = self.encode(format, options)?;
        write_via_temporary(path, &bytes)?;
        Ok(())
    }

    /// Encode the image to the bytes of a file in `format`, in memory.
    ///
    /// [`ImageFormat::Jpeg`](::image::ImageFormat::Jpeg) gives a baseline
    /// JPEG at `options.jpeg_quality` with the chroma sampling of
    /// `options.jpeg_chroma`, standard Huffman tables, a restart marker every
    /// `options.jpeg_restart_interval_mcus` MCUs when that is not 0, and
    /// `options.jpeg_app_segments` after the JFIF header; callers pass
    /// [`ImageEncodeOptions::default`] unless they choose otherwise.
    /// [`ImageFormat::Png`](::image::ImageFormat::Png) gives a lossless PNG at
    /// the `png` crate's fast compression with adaptive filtering. Any other
    /// format the `image` crate encodes 8-bit pixels to (TIFF, BMP, WebP,
    /// ...) is encoded with that crate's defaults, which leave a TIFF
    /// uncompressed. `options.jpeg_quality` must be 1 to 100 whatever the
    /// format, though only a JPEG uses it. The channels are encoded as they are held:
    /// 1 is grey, 3 is RGB and 4 is RGBA. Every format is encoded at 8 bits
    /// per channel.
    ///
    /// The JPEG encoder has no floating-point arithmetic, so the same image
    /// and quality give the same bytes on every run of one machine. It
    /// chooses an AVX2 forward DCT on an x86 CPU that has AVX2 and a scalar
    /// one elsewhere, which do not give the same coefficients for every
    /// block, so the bytes differ between the two.
    ///
    /// The errors are
    /// [`ImageError::Unsupported`](::image::ImageError::Unsupported) for a
    /// format the crate does not encode, or a channel count the format cannot
    /// hold, among them 4 channels to JPEG, whose alpha is refused rather
    /// than dropped;
    /// [`ImageError::Parameter`](::image::ImageError::Parameter) for a
    /// `jpeg_quality` outside 1 to 100, a channel count other than 1, 3 or 4,
    /// a side over 65535 in a JPEG, or a JPEG APP segment whose
    /// number is not 1 to 15 or whose body is over 65533 bytes; and
    /// [`ImageError::Encoding`](::image::ImageError::Encoding) when the
    /// format's encoder refuses the image, such as a WebP side over 16384.
    pub fn encode(
        &self,
        format: ::image::ImageFormat,
        options: &ImageEncodeOptions,
    ) -> Result<Vec<u8>, ::image::ImageError> {
        use ::image::error::{
            EncodingError, ImageFormatHint, ParameterError, ParameterErrorKind, UnsupportedError,
            UnsupportedErrorKind,
        };
        use ::image::{ExtendedColorType, ImageEncoder, ImageError, ImageFormat};

        let parameter_error = |message: String| {
            ImageError::Parameter(ParameterError::from_kind(ParameterErrorKind::Generic(
                message,
            )))
        };
        let jpeg_quality = options.jpeg_quality;
        if !(1..=100).contains(&jpeg_quality) {
            return Err(parameter_error(format!(
                "JPEG quality {jpeg_quality} is outside 1 to 100"
            )));
        }
        let color = match self.channels {
            1 => ExtendedColorType::L8,
            3 => ExtendedColorType::Rgb8,
            4 => ExtendedColorType::Rgba8,
            n => {
                return Err(parameter_error(format!(
                    "an image to write has 1, 3 or 4 channels, not {n}"
                )))
            }
        };
        let mut bytes = Vec::new();
        match format {
            ImageFormat::Jpeg => {
                if self.channels == 4 {
                    return Err(ImageError::Unsupported(
                        UnsupportedError::from_format_and_kind(
                            ImageFormatHint::Exact(ImageFormat::Jpeg),
                            UnsupportedErrorKind::Color(color),
                        ),
                    ));
                }
                let (Ok(width), Ok(height)) =
                    (u16::try_from(self.width), u16::try_from(self.height))
                else {
                    return Err(parameter_error(format!(
                        "a {} x {} image is too large for a JPEG, whose sides are \
                         at most 65535",
                        self.width, self.height
                    )));
                };
                let mut encoder = jpeg_encoder::Encoder::new(&mut bytes, jpeg_quality);
                // The sampling is set whatever the quality, which the crate's
                // own default depends on. At 4:2:0 each chroma sample is the
                // average of its 2x2 block, as libjpeg and so OpenCV write it.
                encoder.set_sampling_factor(match options.jpeg_chroma {
                    JpegChroma::Subsampled420 => jpeg_encoder::SamplingFactor::R_4_2_0,
                    JpegChroma::Full444 => jpeg_encoder::SamplingFactor::R_4_4_4,
                });
                encoder
                    .set_chroma_subsampling_method(jpeg_encoder::ChromaSubsamplingMethod::Average);
                encoder.set_restart_interval(options.jpeg_restart_interval_mcus);
                for (number, body) in &options.jpeg_app_segments {
                    encoder
                        .add_app_segment(*number, body.clone())
                        .map_err(|e| parameter_error(e.to_string()))?;
                }
                // Optimized Huffman tables stay off, though off is the
                // default, to record the choice: with them the encoder writes
                // each component in a scan of its own. Those files are valid,
                // and our reader and OpenCV decode them, but zune-jpeg 0.5.15,
                // the `image` crate's JPEG decoder, returns wrong pixels for
                // them without an error, so other programs built on that
                // crate would misread our files.
                encoder.set_optimized_huffman_tables(false);
                let color_type = if self.channels == 1 {
                    jpeg_encoder::ColorType::Luma
                } else {
                    jpeg_encoder::ColorType::Rgb
                };
                encoder
                    .encode(&self.data, width, height, color_type)
                    .map_err(|e| {
                        ImageError::Encoding(EncodingError::new(
                            ImageFormatHint::Exact(ImageFormat::Jpeg),
                            e,
                        ))
                    })?;
            }
            ImageFormat::Png => {
                ::image::codecs::png::PngEncoder::new_with_quality(
                    &mut bytes,
                    ::image::codecs::png::CompressionType::Fast,
                    ::image::codecs::png::FilterType::Adaptive,
                )
                .write_image(&self.data, self.width, self.height, color)?;
            }
            _ => {
                ::image::write_buffer_with_format(
                    &mut std::io::Cursor::new(&mut bytes),
                    &self.data,
                    self.width,
                    self.height,
                    color,
                    format,
                )?;
            }
        }
        Ok(bytes)
    }

    /// Create a zeroed image with the given dimensions and channel count.
    ///
    /// # Errors
    ///
    /// [`ImageU8Error::Size`] and [`ImageU8Error::NoChannels`], as
    /// [`new`](Self::new) returns them.
    pub fn from_channels(width: u32, height: u32, channels: u32) -> Result<Self, ImageU8Error> {
        let len = Self::byte_count(width, height, channels)?;
        Ok(Self {
            width,
            height,
            channels,
            data: vec![0u8; len],
        })
    }

    /// The bytes an image of this size and channel count holds, or why there
    /// is no such image.
    fn byte_count(width: u32, height: u32, channels: u32) -> Result<usize, ImageU8Error> {
        if channels == 0 {
            return Err(ImageU8Error::NoChannels);
        }
        Ok(check_image_size(width, height, channels as usize)?)
    }

    /// Image width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Number of channels (1, 3, or 4).
    pub fn channels(&self) -> u32 {
        self.channels
    }

    /// Immutable access to the raw pixel data.
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Mutable access to the raw pixel data.
    pub fn data_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Consume the image and return its raw pixel data, in the layout
    /// [`data`](Self::data) describes.
    pub fn into_data(self) -> Vec<u8> {
        self.data
    }

    /// The value of `channel` at pixel `(col, row)`, or `None` when `col`,
    /// `row` or `channel` is past the image's width, height or channels.
    pub fn get_pixel(&self, col: u32, row: u32, channel: u32) -> Option<u8> {
        if col >= self.width || row >= self.height || channel >= self.channels {
            return None;
        }
        let idx = (row as usize) * (self.width as usize) * (self.channels as usize)
            + (col as usize) * (self.channels as usize)
            + (channel as usize);
        Some(self.data[idx])
    }

    /// Downsample by 2x using a box filter: each output pixel is the mean
    /// light of the four input pixels under it, their stored values read and
    /// the mean stored through `gamma`, rounded to the nearest value. An odd
    /// last row or column is dropped. `None` for an image 1 pixel wide or
    /// high, which has no four pixels to average.
    ///
    /// Each channel is averaged on its own. The fourth of 4 channels is
    /// alpha, which is not light, so its stored values are averaged whatever
    /// the gamma; every other channel is light, a one-channel image's
    /// included. An area of one value keeps it at every gamma.
    pub fn downsample_2x(&self, gamma: Gamma) -> Option<Self> {
        let mut out = Self::from_channels(self.width / 2, self.height / 2, self.channels).ok()?;
        let c = self.channels as usize;
        let in_stride = self.width as usize * c;
        let out_stride = out.width as usize * c;
        let filter = gamma.box_filter();
        for (out_row, rows) in out
            .data
            .chunks_exact_mut(out_stride)
            .zip(self.data.chunks_exact(2 * in_stride))
        {
            let (row0, row1) = rows.split_at(in_stride);
            filter.reduce_row(row0, row1, c, out_row);
        }
        Some(out)
    }
}

/// Write `bytes` to `path` through a temporary file beside it that is renamed
/// into place, so a failed write leaves neither a partial file at `path` nor a
/// changed old one. The temporary file is removed whether or not the write
/// succeeds.
///
/// On Windows a file another process holds open cannot be replaced by a
/// rename, which fails with permission denied, though it can still be
/// written. In that case the bytes are written to `path` directly, as
/// `std::fs::write` alone would.
fn write_via_temporary(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    let temporary = temporary_path(path);
    let written = std::fs::write(&temporary, bytes)
        .and_then(|()| std::fs::rename(&temporary, path))
        .or_else(|e| match e.kind() {
            std::io::ErrorKind::PermissionDenied if !path.is_dir() => std::fs::write(path, bytes),
            _ => Err(e),
        });
    // Gone already after a rename; still there after a failure or the direct
    // write.
    let _ = std::fs::remove_file(&temporary);
    written
}

/// A temporary file's path beside `path`, `.<file name>.<process id>-<count>.tmp`,
/// for a write that is renamed into place. The process id and one
/// process-wide count keep two writers apart, whether they are threads of
/// one process or separate processes; the count holds no other state.
pub(crate) fn temporary_path(path: &std::path::Path) -> std::path::PathBuf {
    static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    path.with_file_name(format!(".{name}.{}-{count}.tmp", std::process::id()))
}

/// Whether the image file at `path` stores an alpha channel, read from its
/// header alone, never the pixel data.
///
/// The contents, not the extension, choose the decoder, as in
/// [`ImageU8::read_rgb`]. A caller that writes an image back out reads it with
/// [`ImageU8::read_rgba`] when this is true, so the alpha survives, and with
/// [`ImageU8::read_rgb`] otherwise.
pub fn image_has_alpha(path: &std::path::Path) -> Result<bool, ::image::ImageError> {
    use ::image::ImageDecoder;
    let reader = ::image::ImageReader::open(path)?.with_guessed_format()?;
    if reader.format() == Some(::image::ImageFormat::Jpeg) {
        // A JPEG holds no alpha. Its markers up to the frame header are read
        // by `jpeg-decoder`, as in `ImageU8::read_rgb` and `image_dimensions`,
        // so a frame header one of them refuses the others refuse too. The
        // reader can still refuse a file whose frame header reads, from a
        // later segment (a table or scan header) or its pixel data.
        jpeg_header(reader.into_inner())?;
        return Ok(false);
    }
    Ok(reader.into_decoder()?.color_type().has_alpha())
}

/// The `(width, height)` stored in the header of the image file at `path`,
/// read from the header alone, never the pixel data.
///
/// The contents, not the extension, choose the decoder, as in
/// [`ImageU8::read_rgb`], and a JPEG's header is read by the decoder that
/// reads its pixels. The EXIF orientation is not applied.
///
/// A header that gives a side of 0 or over [`MAX_IMAGE_SIDE`] is refused with
/// [`ImageError::Decoding`](::image::ImageError::Decoding), and the readers
/// ([`ImageU8::read_rgb`], [`ImageU8::read_rgba`] and
/// [`ImageU8::decode_rgb`]) refuse such a file with the same error.
pub fn image_dimensions(path: &std::path::Path) -> Result<(u32, u32), ::image::ImageError> {
    let reader = ::image::ImageReader::open(path)?.with_guessed_format()?;
    if reader.format() == Some(::image::ImageFormat::Jpeg) {
        let info = jpeg_header(reader.into_inner())?;
        return Ok((u32::from(info.width), u32::from(info.height)));
    }
    let format = reader.format();
    let (width, height) = reader.into_dimensions()?;
    refuse_size(format, width, height)?;
    Ok((width, height))
}

/// Decode what `reader` holds, under [`decode_limits`], with the decoder its
/// guessed format names: [`decode_jpeg`] for a JPEG and the `image` crate for
/// every other format.
///
/// An image with a side of 0 is refused by [`refuse_size`]. The JPEG
/// decoders refuse a frame header with one themselves, but some of the
/// `image` crate's (PNM, farbfeld and Radiance HDR among them) decode it to
/// an empty buffer.
fn decode_with_guessed_format<R: std::io::BufRead + std::io::Seek>(
    mut reader: ::image::ImageReader<R>,
) -> Result<::image::DynamicImage, ::image::ImageError> {
    reader.limits(decode_limits());
    let format = reader.format();
    let image = if format == Some(::image::ImageFormat::Jpeg) {
        decode_jpeg(reader.into_inner())?
    } else {
        reader.decode()?
    };
    refuse_size(format, image.width(), image.height())?;
    Ok(image)
}

/// Refuse an image `width` by `height` of a size no [`ImageU8`] has, with a
/// side of 0 or too large, with
/// [`ImageError::Decoding`](::image::ImageError::Decoding) naming `format`:
/// the error [`image_dimensions`] gives for such a header and the readers
/// give for such a file.
fn refuse_size(
    format: Option<::image::ImageFormat>,
    width: u32,
    height: u32,
) -> Result<(), ::image::ImageError> {
    use ::image::error::{DecodingError, ImageFormatHint};
    // The most channels a reader gives an image is the 4 of RGBA.
    let why = match check_image_size(width, height, 4) {
        Ok(_) => return Ok(()),
        Err(ImageSizeError::Empty { .. }) => "has no pixels",
        Err(ImageSizeError::TooLarge { .. }) => "is too large to read",
    };
    Err(::image::ImageError::Decoding(DecodingError::new(
        format.map_or(ImageFormatHint::Unknown, ImageFormatHint::Exact),
        format!("the header gives a {width} x {height} image, which {why}"),
    )))
}

/// Why [`ImageU8::write`] writes no RGB image to `path`, judged by the path's
/// extension alone, to follow the path in a message; `None` when it does.
///
/// It lets a caller refuse a path before the work of making the image. The
/// message lists extensions that are written. A format is tried by encoding an
/// image of one pixel, so `None` is no promise for one format's limit on the
/// size, such as the 256 pixels of an ICO side.
pub fn image_extension_problem(path: &std::path::Path) -> Option<String> {
    use ::image::ImageFormat;

    let writes = |format: ImageFormat| {
        ImageU8::new(1, 1, 3, vec![0; 3])
            .is_ok_and(|image| image.encode(format, &ImageEncodeOptions::default()).is_ok())
    };
    // `from_path` is what `ImageU8::write` chooses the format by. It knows
    // extensions that `extensions_str` leaves out, such as `jfif`.
    if ImageFormat::from_path(path).is_ok_and(writes) {
        return None;
    }
    let mut written: Vec<String> = ImageFormat::all()
        .filter(|&format| writes(format))
        .flat_map(|format| format.extensions_str())
        .map(|extension| format!(".{extension}"))
        .collect();
    written.sort_unstable();
    let given = match path.extension() {
        Some(extension) if !extension.is_empty() => format!(
            "has the extension .{}, which names no image format that is written",
            extension.display()
        ),
        _ => "has no extension to name an image format".to_string(),
    };
    Some(format!(
        "{given}; extensions that work include {}",
        written.join(", ")
    ))
}

/// Read a JPEG's header with the `jpeg-decoder` crate, up to its frame header.
fn jpeg_header<R: std::io::Read>(
    reader: R,
) -> Result<jpeg_decoder::ImageInfo, ::image::ImageError> {
    let mut decoder = jpeg_decoder::Decoder::new(reader);
    decoder.read_info().map_err(jpeg_error)?;
    Ok(decoder.info().expect("set by a successful read_info"))
}

/// Decode the JPEG `reader` holds, ignoring the EXIF orientation as the
/// `image` crate does.
///
/// The file is read into memory once (a file over [`MAX_JPEG_FILE_BYTES`] is
/// refused) and decoded with the `jpeg-decoder` crate. When that decode reads
/// past the end of the bytes, the file is decoded again from the same bytes:
/// by `jpeg-decoder` with an end-of-image marker appended when
/// [`jpeg_layout`] finds a sequential frame with a scan of fewer components
/// than the frame, and by the `image` crate's decoder otherwise. The rules
/// and the reasons for them are in
/// `specs/core/camera/reading-and-writing-images.md` § "Which decoder reads a
/// JPEG".
///
/// A grey file decodes to grey and a colour one to RGB. A CMYK or YCCK file
/// becomes RGB with `r = (255 - c) * (255 - k) / 255` and so on, on the
/// inverted CMYK `jpeg-decoder` returns.
///
/// Refused from the frame header, before any scan is decoded: a frame whose
/// decoded buffer would exceed [`MAX_DECODED_BYTES`], and a lossless frame
/// of a precision other than 8 bits (read from the frame header, since
/// `jpeg-decoder` returns 2 bytes per sample for it while naming an 8-bit
/// pixel format). `jpeg-decoder` itself refuses a DCT frame of any precision
/// but 8.
fn decode_jpeg<R: std::io::Read>(reader: R) -> Result<::image::DynamicImage, ::image::ImageError> {
    use std::io::Read;
    let mut bytes = Vec::new();
    reader
        .take(MAX_JPEG_FILE_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_JPEG_FILE_BYTES {
        return Err(insufficient_memory());
    }
    let mut source = EndTrackingReader::new(&bytes);
    let decoded = decode_jpeg_with_jpeg_decoder(&mut source, &bytes);
    if !source.reached_end {
        return decoded;
    }
    let layout = jpeg_layout(&bytes);
    if layout.sequential
        && layout
            .scan_components
            .iter()
            .any(|&n| n < layout.frame_components)
    {
        let mut ended = bytes.clone();
        ended.extend_from_slice(&[0xFF, 0xD9]);
        return decode_jpeg_with_jpeg_decoder(&mut EndTrackingReader::new(&ended), &ended);
    }
    let mut reader =
        ::image::ImageReader::with_format(std::io::Cursor::new(&bytes), ::image::ImageFormat::Jpeg);
    reader.limits(decode_limits());
    reader.decode()
}

/// The largest decoded buffer [`ImageU8::read_rgb`] and
/// [`ImageU8::read_rgba`] allow a file's decoder, 4 GiB, in place of the
/// `image` crate's default of 512 MiB, which a 200-megapixel photograph
/// exceeds. A header naming a larger image is refused before the buffer is
/// allocated. Why 4 GiB is in `specs/core/camera/reading-and-writing-images.md`
/// § "Rules", "Formats, reading".
const MAX_DECODED_BYTES: u64 = 4 << 30;

/// The `image` crate's limits with its allocation limit set to
/// [`MAX_DECODED_BYTES`].
fn decode_limits() -> ::image::Limits {
    let mut limits = ::image::Limits::default();
    limits.max_alloc = Some(MAX_DECODED_BYTES);
    limits
}

/// The largest JPEG file [`decode_jpeg`] reads into memory, 8 GiB: twice
/// [`MAX_DECODED_BYTES`]. A larger file is refused before it is read, as its
/// pixels would be refused anyway unless it is padded with data after the
/// image.
const MAX_JPEG_FILE_BYTES: u64 = 2 * MAX_DECODED_BYTES;

/// Refuse a decoded buffer of `bytes` bytes when it exceeds
/// [`MAX_DECODED_BYTES`].
fn check_decoded_bytes(bytes: u64) -> Result<(), ::image::ImageError> {
    if bytes > MAX_DECODED_BYTES {
        return Err(insufficient_memory());
    }
    Ok(())
}

/// The `image` crate's error for a decode that would need too much memory.
fn insufficient_memory() -> ::image::ImageError {
    ::image::ImageError::Limits(::image::error::LimitError::from_kind(
        ::image::error::LimitErrorKind::InsufficientMemory,
    ))
}

/// Decode a JPEG from `source` with `jpeg-decoder`, refusing what
/// [`decode_jpeg`] lists before decoding any scan. `bytes` is the whole file,
/// for the frame header's precision.
fn decode_jpeg_with_jpeg_decoder(
    source: &mut EndTrackingReader<'_>,
    bytes: &[u8],
) -> Result<::image::DynamicImage, ::image::ImageError> {
    use ::image::{DynamicImage, GrayImage, RgbImage};
    use jpeg_decoder::{CodingProcess, PixelFormat};

    let mut decoder = jpeg_decoder::Decoder::new(source);
    decoder.read_info().map_err(jpeg_error)?;
    let info = decoder.info().expect("set by a successful read_info");
    let (width, height) = (u32::from(info.width), u32::from(info.height));
    let channels: u64 = match info.pixel_format {
        PixelFormat::L8 => 1,
        PixelFormat::RGB24 => 3,
        PixelFormat::CMYK32 => 4,
        PixelFormat::L16 => return Err(jpeg_unsupported("greyscale JPEG of more than 8 bits")),
    };
    if info.coding_process == CodingProcess::Lossless && jpeg_layout(bytes).precision != Some(8) {
        return Err(jpeg_unsupported(
            "lossless JPEG of a precision other than 8 bits",
        ));
    }
    let expected = u64::from(width) * u64::from(height) * channels;
    check_decoded_bytes(expected)?;
    let pixels = decoder.decode().map_err(jpeg_error)?;
    if pixels.len() as u64 != expected {
        return Err(jpeg_error(jpeg_decoder::Error::Format(
            "decoded buffer does not match the image size".to_owned(),
        )));
    }
    match info.pixel_format {
        PixelFormat::L8 => Ok(DynamicImage::ImageLuma8(
            GrayImage::from_raw(width, height, pixels).expect("the buffer length is checked"),
        )),
        PixelFormat::RGB24 => Ok(DynamicImage::ImageRgb8(
            RgbImage::from_raw(width, height, pixels).expect("the buffer length is checked"),
        )),
        PixelFormat::CMYK32 => {
            let rgb = pixels
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|&[c, m, y, k]| {
                    let k = 255 - u32::from(k);
                    let channel = |c: u8| (((255 - u32::from(c)) * k + 127) / 255) as u8;
                    [channel(c), channel(m), channel(y)]
                })
                .collect();
            Ok(DynamicImage::ImageRgb8(
                RgbImage::from_raw(width, height, rgb).expect("the buffer length is checked"),
            ))
        }
        PixelFormat::L16 => unreachable!("refused before decoding"),
    }
}

/// What a JPEG's marker segments say about how it is coded, as far as
/// [`jpeg_layout`] could read them.
#[derive(Debug, Default, PartialEq)]
struct JpegLayout {
    /// The sample precision in bits of the first frame header, if one was read.
    precision: Option<u8>,
    /// Whether that frame is sequential DCT with Huffman coding (SOF0 baseline
    /// or SOF1 extended), the frames a scan may hold some components of
    /// without being progressive.
    sequential: bool,
    /// The number of components in that frame.
    frame_components: u8,
    /// The number of components each scan header holds, in file order.
    scan_components: Vec<u8>,
}

/// Read the marker segments of the JPEG `bytes` up to its end-of-image
/// marker or the end of the bytes, finding each marker as `jpeg-decoder`'s
/// `read_marker` does: bytes up to the next `FF` are skipped (scan data, or
/// stray bytes between segments, which libjpeg also allows), any further
/// `FF` fill bytes are skipped, and `FF 00`, a stuffed byte inside scan data,
/// is not a marker. A segment whose length runs past the end ends the read.
fn jpeg_layout(bytes: &[u8]) -> JpegLayout {
    let mut layout = JpegLayout::default();
    let mut at = 0;
    let next_marker = |at: &mut usize| -> Option<u8> {
        loop {
            while *bytes.get(*at)? != 0xFF {
                *at += 1;
            }
            *at += 1;
            let mut byte = *bytes.get(*at)?;
            while byte == 0xFF {
                *at += 1;
                byte = *bytes.get(*at)?;
            }
            *at += 1;
            if byte != 0x00 {
                return Some(byte);
            }
        }
    };
    while let Some(marker) = next_marker(&mut at) {
        match marker {
            // SOI, TEM and the restart markers have no segment.
            0x01 | 0xD0..=0xD8 => continue,
            // End of image.
            0xD9 => break,
            _ => {}
        }
        // A 2-byte length that counts itself, then the body.
        let Some(&[high, low]) = bytes.get(at..at + 2) else {
            break;
        };
        let length = usize::from(u16::from_be_bytes([high, low]));
        let Some(body) = bytes.get(at + 2..at + length.max(2)) else {
            break;
        };
        match marker {
            // SOF0-SOF15, other than DHT (C4), JPG (C8) and DAC (CC).
            0xC0..=0xCF if !matches!(marker, 0xC4 | 0xC8 | 0xCC) => {
                if layout.precision.is_none() && body.len() >= 6 {
                    layout.precision = Some(body[0]);
                    layout.frame_components = body[5];
                    layout.sequential = matches!(marker, 0xC0 | 0xC1);
                }
            }
            0xDA => layout.scan_components.extend(body.first()),
            _ => {}
        }
        at += length.max(2);
    }
    layout
}

/// A reader over a JPEG held in memory that records whether a read asked for
/// bytes past its end. `jpeg-decoder` stops at the end-of-image marker, so it
/// reads past the end only of a file that is cut short, lacks the marker, or
/// has segment lengths that run past its end.
struct EndTrackingReader<'a> {
    rest: &'a [u8],
    reached_end: bool,
}

impl<'a> EndTrackingReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            rest: bytes,
            reached_end: false,
        }
    }
}

impl std::io::Read for EndTrackingReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.rest.read(buf)?;
        if n < buf.len() {
            self.reached_end = true;
        }
        Ok(n)
    }
}

/// The `image` crate's error for a JPEG feature the reader does not support.
fn jpeg_unsupported(feature: &str) -> ::image::ImageError {
    use ::image::error::{ImageFormatHint, UnsupportedError, UnsupportedErrorKind};
    ::image::ImageError::Unsupported(UnsupportedError::from_format_and_kind(
        ImageFormatHint::Exact(::image::ImageFormat::Jpeg),
        UnsupportedErrorKind::GenericFeature(feature.to_owned()),
    ))
}

/// The `image` crate's error for a `jpeg-decoder` error.
pub(crate) fn jpeg_error(e: jpeg_decoder::Error) -> ::image::ImageError {
    use ::image::error::{DecodingError, ImageFormatHint};
    match e {
        jpeg_decoder::Error::Io(io) => ::image::ImageError::IoError(io),
        e => ::image::ImageError::Decoding(DecodingError::new(
            ImageFormatHint::Exact(::image::ImageFormat::Jpeg),
            e,
        )),
    }
}

/// Pyramid of [`ImageU8`] images, each level a 2x2 box-filtered downsample of
/// the one below ([`ImageU8::downsample_2x`]), for mip and anisotropic
/// resampling.
///
/// A pyramid holds every level whole, or, made by
/// [`from_regions`](Self::from_regions), a rectangle of each level a render
/// reads: a view-region pyramid. Each level keeps its held rectangle's
/// top-left pixel in the full level ([`level_origin`](Self::level_origin))
/// and the full level's size ([`level_full_size`](Self::level_full_size)); a
/// whole level has the origin `[0, 0]`. The samplers read every pyramid at
/// full-level coordinates.
pub struct ImageU8Pyramid {
    levels: Vec<ImageU8>,
    /// Each level's held rectangle's top-left pixel in the full level.
    origins: Vec<[u32; 2]>,
    /// Each full level's size.
    full_sizes: Vec<[u32; 2]>,
}

/// Why [`ImageU8Pyramid::build`] or [`ImageU8Pyramid::from_image`] refused
/// to build a pyramid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageU8PyramidError {
    /// `num_levels` is 0; a pyramid holds at least level 0, the image itself.
    NoLevels,
}

impl std::fmt::Display for ImageU8PyramidError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoLevels => write!(
                f,
                "a pyramid holds at least one level, the image itself, but 0 levels were asked for"
            ),
        }
    }
}

impl std::error::Error for ImageU8PyramidError {}

impl ImageU8Pyramid {
    /// The full pyramid depth for an image of `width x height`: every level
    /// with both sides at least 1 px, so the last is 1 px on the short side,
    /// and an image 1 px wide or high has level 0 alone. A side of 0, which no
    /// image has, counts as 1.
    ///
    /// What a kernel that picks its own level per sample is given, so a
    /// footprint of any size finds a level to read. Every caller that builds a
    /// pyramid for the patch kernels from a list of photographs uses this, so
    /// two of them handed the same image build the same levels.
    pub fn full_levels(width: u32, height: u32) -> usize {
        width.min(height).max(1).ilog2() as usize + 1
    }

    /// Build a pyramid from a full-resolution image.
    ///
    /// Level 0 is a copy of the input. Each subsequent level is
    /// [`ImageU8::downsample_2x`] of the one before, through `gamma`. The
    /// pyramid has `num_levels` entries total, or fewer where a level would be
    /// less than one pixel wide or high; [`ImageU8PyramidError::NoLevels`] when
    /// `num_levels` is 0.
    pub fn build(
        image: &ImageU8,
        num_levels: usize,
        gamma: Gamma,
    ) -> Result<Self, ImageU8PyramidError> {
        Self::from_image(
            ImageU8::new(
                image.width,
                image.height,
                image.channels,
                image.data.clone(),
            )
            .expect("the data holds one byte per channel of every pixel"),
            num_levels,
            gamma,
        )
    }

    /// Build a pyramid from an image it takes over, so that level 0 is
    /// that image itself.
    ///
    /// The same pyramid [`Self::build`] produces, without the full-resolution
    /// copy: a caller that already owns the pixels and has no other use for
    /// them hands them over, and the megabytes of a photograph are moved rather
    /// than duplicated. `build` is this call after its own copy, so the two
    /// share one downsample loop and cannot disagree about a level.
    ///
    /// Returns [`ImageU8PyramidError::NoLevels`] when `num_levels` is 0.
    pub fn from_image(
        image: ImageU8,
        num_levels: usize,
        gamma: Gamma,
    ) -> Result<Self, ImageU8PyramidError> {
        if num_levels == 0 {
            return Err(ImageU8PyramidError::NoLevels);
        }
        let mut levels = vec![image];
        while levels.len() < num_levels {
            // Stop at a level 1 pixel wide or high.
            let Some(next) = levels.last().and_then(|prev| prev.downsample_2x(gamma)) else {
                break;
            };
            levels.push(next);
        }

        Ok(Self::whole(levels))
    }

    /// A pyramid of whole levels.
    fn whole(levels: Vec<ImageU8>) -> Self {
        let full_sizes = levels.iter().map(|l| [l.width, l.height]).collect();
        Self {
            origins: vec![[0, 0]; levels.len()],
            full_sizes,
            levels,
        }
    }

    /// Access a specific pyramid level. Level 0 is full resolution.
    ///
    /// The pixels the pyramid holds of it: the whole level, or the rectangle
    /// from [`level_origin`](Self::level_origin) of a pyramid made by
    /// [`from_regions`](Self::from_regions), where a level it does not hold
    /// is a 1 x 1 black image.
    pub fn level(&self, i: usize) -> &ImageU8 {
        &self.levels[i]
    }

    /// The top-left pixel, in the full level, of the rectangle of level `i`
    /// the pyramid holds; `[0, 0]` for a whole level.
    pub fn level_origin(&self, i: usize) -> [u32; 2] {
        self.origins[i]
    }

    /// The size of the full level `i`; `[0, 0]` for a level a pyramid made by
    /// [`from_regions`](Self::from_regions) does not hold.
    pub fn level_full_size(&self, i: usize) -> [u32; 2] {
        self.full_sizes[i]
    }

    /// Number of levels actually built (may be less than requested if the
    /// image became too small).
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    /// The pixel bytes held across every level: what the pyramid costs in
    /// memory, not counting the small per-level headers.
    pub fn byte_len(&self) -> usize {
        self.levels.iter().map(|level| level.data.len()).sum()
    }
}

/// Float image plus per-channel image gradient `(∂I/∂x, ∂I/∂y)` in source-pixel
/// coords. Produced by
/// [`remap_aniso_with_grad`](super::remap::remap_aniso_with_grad) /
/// [`remap_bilinear_with_grad`](super::remap::remap_bilinear_with_grad) (or the
/// `_into` variants) and consumed by the photometric subpixel refiner;
/// the values are *not* rounded to `u8` (the refiner needs the unquantized
/// gradient and an in-range float value for the GN normal equations).
///
/// Storage layout per output pixel `(col, row)` and channel `ch`:
/// `idx = (row * width + col) * channels + ch` for each of the three buffers.
///
/// Designed for scratch reuse: callers that render many tiles back-to-back
/// (e.g. the per-GN-step gradient build in
/// [`keypoint_subpixel`](crate::patch::keypoint_subpixel)) hold one of these as
/// a scratch field, [`resize`](Self::resize) it for the new tile's shape (cheap
/// when shape is unchanged), and pass it as the `out` of an `_into` variant.
pub struct ImageF32WithGrad {
    width: u32,
    height: u32,
    channels: u32,
    pub(super) value: Vec<f32>,
    pub(super) grad_x: Vec<f32>,
    pub(super) grad_y: Vec<f32>,
}

impl ImageF32WithGrad {
    /// An empty image, sized 0×0×0. Reuse via [`resize`](Self::resize).
    pub fn empty() -> Self {
        Self {
            width: 0,
            height: 0,
            channels: 0,
            value: Vec::new(),
            grad_x: Vec::new(),
            grad_y: Vec::new(),
        }
    }

    /// Resize the buffers to fit a `width × height × channels` image, zeroing
    /// every pixel. Reuses the existing allocation when the new total fits.
    pub fn resize(&mut self, width: u32, height: u32, channels: u32) {
        let total = width as usize * height as usize * channels as usize;
        self.width = width;
        self.height = height;
        self.channels = channels;
        self.value.clear();
        self.value.resize(total, 0.0);
        self.grad_x.clear();
        self.grad_x.resize(total, 0.0);
        self.grad_y.clear();
        self.grad_y.resize(total, 0.0);
    }

    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }
    pub fn channels(&self) -> u32 {
        self.channels
    }

    /// `(value, ∂I/∂x, ∂I/∂y)` at output pixel `(col, row)`, channel `ch`, or
    /// `None` past the image's width, height or channels, as
    /// [`ImageU8::get_pixel`] answers. In inner-loop callers prefer
    /// [`value`](Self::value) / [`grad_x`](Self::grad_x) / [`grad_y`](Self::grad_y)
    /// and walk by raw index to avoid the per-access bounds check.
    pub fn get_pixel_with_grad(&self, col: u32, row: u32, ch: u32) -> Option<(f32, f32, f32)> {
        if col >= self.width || row >= self.height || ch >= self.channels {
            return None;
        }
        let idx = (row as usize * self.width as usize + col as usize) * self.channels as usize
            + ch as usize;
        Some((self.value[idx], self.grad_x[idx], self.grad_y[idx]))
    }

    /// Raw value slice (`channels`-interleaved, row-major). Use with the public
    /// `width()`/`height()`/`channels()` to compute the per-pixel index. Public
    /// so hot inner-loop callers (the photometric refiner) can index without
    /// per-access bounds checks beyond the slice's own range check.
    pub fn value(&self) -> &[f32] {
        &self.value
    }
    pub fn grad_x(&self) -> &[f32] {
        &self.grad_x
    }
    pub fn grad_y(&self) -> &[f32] {
        &self.grad_y
    }
}

#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod tests;
