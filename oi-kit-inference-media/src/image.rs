//! Shared decoded-image validation and transforms.

#[cfg(feature = "image")]
use image::{imageops::FilterType, ImageBuffer, Rgb};

use crate::{MediaError, ProcessedMediaDtype};

/// Host RGB resize and per-channel normalization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RgbTransformPlan {
    /// Target image height.
    pub height: usize,
    /// Target image width.
    pub width: usize,
    /// Pixel interpolation selected by the family processor.
    pub resample: RgbResample,
    /// Arithmetic applied before channel normalization.
    pub rescale: Rgb8Rescale,
    /// Per-channel normalization mean.
    pub mean: [f32; 3],
    /// Per-channel normalization standard deviation.
    pub std: [f32; 3],
}

/// Backend-neutral pixel interpolation policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RgbResample {
    /// Bilinear interpolation aligned to the image corners, truncating to RGB8.
    BilinearAlignCorners,
    /// Bicubic interpolation.
    Bicubic,
    /// Antialiased cubic interpolation with RGB8 rounding after each axis.
    AntialiasedBicubic,
    /// Three-lobe Lanczos interpolation with RGB8 rounding after each axis.
    Lanczos3,
}

/// Resizes and normalizes a validated RGB8 view using the requested arithmetic.
pub fn transform_rgb8(
    source: RgbImageView<'_>,
    plan: RgbTransformPlan,
) -> Result<NormalizedImage, MediaError> {
    let resized = resize_for_transform(source, plan)?;
    let pixels = resized.as_ref().map_or(source, RgbImage::as_view);
    normalize_rgb8(pixels, plan.rescale, plan.mean, plan.std)
}

pub(crate) fn resize_for_transform(
    source: RgbImageView<'_>,
    plan: RgbTransformPlan,
) -> Result<Option<RgbImage>, MediaError> {
    let width = u32::try_from(plan.width)
        .map_err(|_| MediaError::invalid("RGB target width exceeds u32"))?;
    let height = u32::try_from(plan.height)
        .map_err(|_| MediaError::invalid("RGB target height exceeds u32"))?;
    let resample_available = match plan.resample {
        RgbResample::Bicubic | RgbResample::Lanczos3 => cfg!(feature = "image"),
        RgbResample::BilinearAlignCorners | RgbResample::AntialiasedBicubic => true,
    };
    if resample_available && (width, height) == (source.width, source.height) {
        return Ok(None);
    }
    let resized = match plan.resample {
        RgbResample::BilinearAlignCorners => {
            resize_rgb8_bilinear_align_corners(source, width, height)?
        }
        RgbResample::Bicubic => resize_rgb8_bicubic(source, width, height)?,
        RgbResample::AntialiasedBicubic => resize_rgb8_antialiased_bicubic(source, width, height)?,
        RgbResample::Lanczos3 => resize_rgb8_lanczos3(source, width, height)?,
    };
    Ok(Some(resized))
}

/// Memory order of a normalized RGB output buffer.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum NormalizedImageLayout {
    /// Contiguous `[channels, height, width]` order.
    ChannelsHeightWidth,
}

/// Borrowed RGB8 image pixels.
#[derive(Debug, Clone, Copy)]
pub struct RgbImageView<'a> {
    pixels: &'a [u8],
    width: u32,
    height: u32,
    row_stride: usize,
}

impl<'a> RgbImageView<'a> {
    /// Creates an RGB8 image view with tightly packed rows.
    pub fn packed(pixels: &'a [u8], width: u32, height: u32) -> Result<Self, MediaError> {
        let row_stride = width as usize * 3;
        Self::with_row_stride(pixels, width, height, row_stride)
    }

    /// Creates an RGB8 image view with an explicit byte stride between rows.
    pub fn with_row_stride(
        pixels: &'a [u8],
        width: u32,
        height: u32,
        row_stride: usize,
    ) -> Result<Self, MediaError> {
        if width == 0 || height == 0 {
            return Err(MediaError::invalid(format!(
                "image dimensions must be positive, got {width}x{height}"
            )));
        }
        let packed_stride = width as usize * 3;
        if row_stride < packed_stride {
            return Err(MediaError::invalid(format!(
                "RGB8 row stride {row_stride} is smaller than packed row size {packed_stride}"
            )));
        }
        let required = row_stride
            .checked_mul(height.saturating_sub(1) as usize)
            .and_then(|prefix| prefix.checked_add(packed_stride))
            .ok_or_else(|| MediaError::invalid("image buffer dimensions overflow"))?;
        if pixels.len() < required {
            return Err(MediaError::invalid(format!(
                "RGB8 image requires at least {required} bytes, got {}",
                pixels.len()
            )));
        }
        Ok(Self {
            pixels,
            width,
            height,
            row_stride,
        })
    }

    /// Image width in pixels.
    pub fn width(self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    pub fn height(self) -> u32 {
        self.height
    }

    pub(crate) fn row(self, y: usize) -> &'a [u8] {
        &self.pixels[y * self.row_stride..][..self.width as usize * 3]
    }

    /// Returns tightly packed row-major RGB pixels without row padding.
    pub fn packed_pixels(self) -> Vec<u8> {
        self.packed_bytes().into_owned()
    }

    fn packed_bytes(self) -> std::borrow::Cow<'a, [u8]> {
        let packed_stride = self.width as usize * 3;
        if self.row_stride == packed_stride {
            return std::borrow::Cow::Borrowed(
                &self.pixels[..packed_stride * self.height as usize],
            );
        }
        let mut packed = Vec::with_capacity(packed_stride * self.height as usize);
        for row in 0..self.height as usize {
            let start = row * self.row_stride;
            packed.extend_from_slice(&self.pixels[start..start + packed_stride]);
        }
        std::borrow::Cow::Owned(packed)
    }
}

/// Owned, tightly packed RGB8 image.
#[derive(Debug, Clone)]
pub struct RgbImage {
    pixels: Vec<u8>,
    width: u32,
    height: u32,
}

/// Composites straight-alpha RGBA8 samples onto an explicit RGB8 background.
/// Integer rounding follows byte-space image compositing; no alpha is discarded.
pub fn composite_rgba8(
    pixels: &[u8],
    width: u32,
    height: u32,
    row_stride: usize,
    background: [u8; 3],
) -> Result<RgbImage, MediaError> {
    let packed = (width as usize)
        .checked_mul(4)
        .ok_or_else(|| MediaError::invalid("RGBA row geometry overflow"))?;
    let length = row_stride
        .checked_mul(height.saturating_sub(1) as usize)
        .and_then(|n| n.checked_add(packed))
        .ok_or_else(|| MediaError::invalid("RGBA buffer geometry overflow"))?;
    if width == 0 || height == 0 || row_stride < packed || pixels.len() < length {
        return Err(MediaError::invalid("invalid RGBA buffer geometry"));
    }
    let count = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| MediaError::invalid("composited RGB buffer overflow"))?;
    let mut rgb = Vec::with_capacity(count);
    for row in 0..height as usize {
        for pixel in pixels[row * row_stride..][..packed].chunks_exact(4) {
            let alpha = u32::from(pixel[3]);
            for channel in 0..3 {
                rgb.push(
                    ((u32::from(pixel[channel]) * alpha
                        + u32::from(background[channel]) * (255 - alpha)
                        + 127)
                        / 255) as u8,
                );
            }
        }
    }
    Ok(RgbImage {
        pixels: rgb,
        width,
        height,
    })
}

impl RgbImage {
    /// Borrows this image as an RGB8 view.
    pub fn as_view(&self) -> RgbImageView<'_> {
        RgbImageView {
            pixels: &self.pixels,
            width: self.width,
            height: self.height,
            row_stride: self.width as usize * 3,
        }
    }

    /// Returns tightly packed RGB8 pixels.
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// Transfers the tightly packed RGB8 pixel buffer.
    pub fn into_pixels(self) -> Vec<u8> {
        self.pixels
    }

    /// Image width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }
}

/// Owned normalized image in channel-first `[channels, height, width]` order.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedImage {
    data: Vec<f32>,
    channels: usize,
    width: usize,
    height: usize,
}

impl NormalizedImage {
    /// Scalar dtype of every value.
    pub const fn dtype(&self) -> ProcessedMediaDtype {
        ProcessedMediaDtype::F32
    }

    /// Explicit memory layout.
    pub const fn layout(&self) -> NormalizedImageLayout {
        NormalizedImageLayout::ChannelsHeightWidth
    }

    /// Logical `[channels, height, width]` shape.
    pub const fn shape(&self) -> [usize; 3] {
        [self.channels, self.height, self.width]
    }

    /// Returns normalized channel-first pixels.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Number of channels.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Image width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Image height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Returns one channel-first pixel.
    pub fn get(&self, channel: usize, y: usize, x: usize) -> f32 {
        self.data[(channel * self.height + y) * self.width + x]
    }
}

/// Estimated additional live buffer usage for resize followed by F32 normalization.
/// Excludes the borrowed input, allocator bookkeeping and fixed object headers.
/// Resize scratch allocations may vary across compatible `image` releases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RgbPreparationBuffers {
    /// Final channel-first normalized data.
    pub normalized_bytes: u64,
    /// Estimated peak bytes in additional data buffers, including the final result.
    pub peak_bytes: u64,
}

/// Estimates peak buffer usage for RGB8 bicubic/Lanczos resize and normalization without allocating pixels.
/// Includes the packed source copy, RGBA32F vertical intermediate, resized RGB8,
/// normalized F32 output, and a conservative interpolation-weight growth allowance.
pub fn rgb_preparation_buffers(
    source_width: u32,
    source_height: u32,
    width: u32,
    height: u32,
) -> Result<RgbPreparationBuffers, MediaError> {
    let overflow = || MediaError::invalid("RGB preparation buffer geometry overflow");
    if [source_width, source_height, width, height].contains(&0) {
        return Err(MediaError::invalid(
            "RGB preparation dimensions must be positive",
        ));
    }
    let product = |a: u64, b: u64, c: u64| {
        a.checked_mul(b)
            .and_then(|v| v.checked_mul(c))
            .ok_or_else(overflow)
    };
    let rgb = product(width.into(), height.into(), 3)?;
    let normalized_bytes = rgb.checked_mul(4).ok_or_else(overflow)?;
    let normalization = rgb.checked_add(normalized_bytes).ok_or_else(overflow)?;
    let peak_bytes = if (source_width, source_height) == (width, height) {
        normalization
    } else {
        let source = product(source_width.into(), source_height.into(), 3)?;
        let intermediate = product(source_width.into(), height.into(), 16)?;
        // Interpolation weights cover at most one source axis. This also
        // bounds two F64 buffers during growth, or F64 taps alongside
        // their fixed-point i16 coefficients during filtering.
        let weights = u64::from(source_width.max(source_height).max(4))
            .checked_mul(16)
            .ok_or_else(overflow)?;
        source
            .checked_add(intermediate)
            .and_then(|v| v.checked_add(rgb))
            .and_then(|v| v.checked_add(weights))
            .ok_or_else(overflow)?
            .max(normalization)
    };
    if peak_bytes > isize::MAX as u64 {
        return Err(overflow());
    }
    Ok(RgbPreparationBuffers {
        normalized_bytes,
        peak_bytes,
    })
}

/// Resizes an RGB8 image using bicubic interpolation.
pub fn resize_rgb8_bicubic(
    image: RgbImageView<'_>,
    width: u32,
    height: u32,
) -> Result<RgbImage, MediaError> {
    #[cfg(feature = "image")]
    {
        resize_rgb8_bicubic_enabled(image, width, height)
    }
    #[cfg(not(feature = "image"))]
    {
        let _ = (image, width, height);
        Err(MediaError::invalid(
            "Catmull-Rom RGB resize requires the `image` feature",
        ))
    }
}

#[cfg(feature = "image")]
fn resize_rgb8_bicubic_enabled(
    image: RgbImageView<'_>,
    width: u32,
    height: u32,
) -> Result<RgbImage, MediaError> {
    if width == 0 || height == 0 {
        return Err(MediaError::invalid(format!(
            "resize dimensions must be positive, got {width}x{height}"
        )));
    }
    if width == image.width && height == image.height {
        return Ok(RgbImage {
            pixels: image.packed_pixels(),
            width,
            height,
        });
    }
    let source =
        ImageBuffer::<Rgb<u8>, _>::from_raw(image.width, image.height, image.packed_bytes())
            .ok_or_else(|| MediaError::invalid("failed to construct RGB8 image buffer"))?;
    let resized = image::imageops::resize(&source, width, height, FilterType::CatmullRom);
    Ok(RgbImage {
        pixels: resized.into_raw(),
        width,
        height,
    })
}

/// Resizes an RGB8 image with corner-aligned bilinear interpolation and byte truncation.
pub fn resize_rgb8_bilinear_align_corners(
    image: RgbImageView<'_>,
    width: u32,
    height: u32,
) -> Result<RgbImage, MediaError> {
    if width == 0 || height == 0 {
        return Err(MediaError::invalid("resize dimensions must be positive"));
    }
    if width == image.width && height == image.height {
        return Ok(RgbImage {
            pixels: image.packed_pixels(),
            width,
            height,
        });
    }
    let count = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| MediaError::invalid("bilinear resize storage overflow"))?;
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(count)
        .map_err(|_| MediaError::invalid("could not allocate bilinear resize output"))?;
    let ratio = |input: u32, output: u32| {
        if output > 1 {
            (input - 1) as f32 / (output - 1) as f32
        } else {
            0.0
        }
    };
    let x_ratio = ratio(image.width, width);
    let y_ratio = ratio(image.height, height);
    let coordinate = |index: u32, scale: f32, limit: u32| {
        let position = index as f32 * scale;
        let first = (position as usize).min(limit as usize - 1);
        let second = (first + 1).min(limit as usize - 1);
        (first, second, position - first as f32)
    };
    let lerp = |a: f32, b: f32, t: f32| (b - a).mul_add(t, a);
    for y in 0..height {
        let (y0, y1, dy) = coordinate(y, y_ratio, image.height);
        for x in 0..width {
            let (x0, x1, dx) = coordinate(x, x_ratio, image.width);
            for channel in 0..3 {
                let at = |x, y| f32::from(image.pixels[y * image.row_stride + 3 * x + channel]);
                let top = lerp(at(x0, y0), at(x1, y0), dx);
                let bottom = lerp(at(x0, y1), at(x1, y1), dx);
                pixels.push(lerp(top, bottom, dy) as u8);
            }
        }
    }
    Ok(RgbImage {
        pixels,
        width,
        height,
    })
}

/// Resizes with a three-lobe antialiased Lanczos filter. Each separable pass
/// uses fixed-point weights and rounds and clips the result to RGB8.
pub fn resize_rgb8_lanczos3(
    image: RgbImageView<'_>,
    width: u32,
    height: u32,
) -> Result<RgbImage, MediaError> {
    #[cfg(feature = "image")]
    {
        resize_antialiased(image, width, height, Kernel::Lanczos3)
    }
    #[cfg(not(feature = "image"))]
    {
        let _ = (image, width, height);
        Err(MediaError::invalid(
            "Lanczos3 RGB resize requires the `image` feature",
        ))
    }
}

/// Rescaling operation applied before channel normalization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Rgb8Rescale {
    /// Multiply the byte by a supplied factor.
    Multiply(f32),
    /// Divide the byte by a supplied divisor, with one FP32 division.
    Divide(f32),
}

/// Rescales and normalizes RGB8 pixels, returning channel-first data.
pub fn rescale_and_normalize_rgb8(
    image: RgbImageView<'_>,
    rescale_factor: f32,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<NormalizedImage, MediaError> {
    normalize_rgb8(image, Rgb8Rescale::Multiply(rescale_factor), mean, std)
}

pub(crate) fn validate_rgb_normalization(
    rescale: Rgb8Rescale,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<(), MediaError> {
    let valid = match rescale {
        Rgb8Rescale::Multiply(factor) => factor.is_finite(),
        Rgb8Rescale::Divide(divisor) => divisor.is_finite() && divisor != 0.0,
    };
    if !valid {
        return Err(MediaError::invalid(format!(
            "invalid RGB rescale {rescale:?}"
        )));
    }
    if mean.iter().any(|value| !value.is_finite()) {
        return Err(MediaError::invalid(format!(
            "image normalization means must be finite, got {mean:?}"
        )));
    }
    if std.iter().any(|value| *value == 0.0 || !value.is_finite()) {
        return Err(MediaError::invalid(format!(
            "image normalization standard deviations must be finite and nonzero, got {std:?}"
        )));
    }
    Ok(())
}

pub(crate) fn normalized_byte(byte: u8, rescale: Rgb8Rescale, mean: f32, std: f32) -> f32 {
    let value = f32::from(byte);
    let value = match rescale {
        Rgb8Rescale::Multiply(factor) => value * factor,
        Rgb8Rescale::Divide(divisor) => value / divisor,
    };
    (value - mean) / std
}

/// Rescales and normalizes RGB8 pixels with the selected arithmetic.
pub fn normalize_rgb8(
    image: RgbImageView<'_>,
    rescale: Rgb8Rescale,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<NormalizedImage, MediaError> {
    validate_rgb_normalization(rescale, mean, std)?;
    let width = image.width as usize;
    let height = image.height as usize;
    let mut data = vec![0.0f32; 3 * width * height];
    for y in 0..height {
        let row = image.row(y);
        for x in 0..width {
            for channel in 0..3 {
                let normalized =
                    normalized_byte(row[x * 3 + channel], rescale, mean[channel], std[channel]);
                if !normalized.is_finite() {
                    return Err(MediaError::invalid(
                        "image normalization produced a non-finite value",
                    ));
                }
                data[(channel * height + y) * width + x] = normalized;
            }
        }
    }
    Ok(NormalizedImage {
        data,
        channels: 3,
        width,
        height,
    })
}

/// Resizes floating RGB samples using a separable four-tap cubic kernel with
/// half-pixel coordinates and replicated borders, then normalizes into CHW.
/// Values retain cubic overshoot. At most four resized source rows are retained.
pub fn resize_and_normalize_rgb8_cubic(
    image: RgbImageView<'_>,
    width: u32,
    height: u32,
    coefficient: f32,
    rescale_factor: f32,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<NormalizedImage, MediaError> {
    if width == 0
        || height == 0
        || !coefficient.is_finite()
        || !rescale_factor.is_finite()
        || mean.iter().any(|x| !x.is_finite())
        || std.iter().any(|x| !x.is_finite() || *x <= 0.0)
    {
        return Err(MediaError::invalid(
            "invalid floating cubic resize or normalization",
        ));
    }
    let count = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| MediaError::invalid("cubic resize output overflow"))?;
    let weights = |destination: u32, source: u32, target: u32| {
        let coordinate = ((destination as f64 + 0.5) * source as f64 / target as f64 - 0.5) as f32;
        let origin = coordinate.floor() as i64;
        let x = coordinate - coordinate.floor();
        let a = coefficient;
        let c0 = ((a * (x + 1.0) - 5.0 * a) * (x + 1.0) + 8.0 * a) * (x + 1.0) - 4.0 * a;
        let c1 = ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
        let inverse = 1.0 - x;
        let c2 = ((a + 2.0) * inverse - (a + 3.0)) * inverse * inverse + 1.0;
        let c3 = 1.0 - c0 - c1 - c2;
        let indices = std::array::from_fn::<_, 4, _>(|i| {
            (origin + i as i64 - 1).clamp(0, source as i64 - 1) as usize
        });
        (indices, [c0, c1, c2, c3])
    };
    let columns: Vec<_> = (0..width).map(|x| weights(x, image.width, width)).collect();
    // Four consecutive source rows occupy distinct slots. Clamped border taps
    // can reference the same row more than once.
    let mut rows = [const { (None, Vec::new()) }; 4];
    let mut data = vec![0.0; count];
    for y in 0..height {
        let (indices, vertical) = weights(y, image.height, height);
        for &row in &indices {
            let (cached, values) = &mut rows[row % 4];
            if *cached == Some(row) {
                continue;
            }
            let source = &image.pixels[row * image.row_stride..][..image.width as usize * 3];
            values.resize(width as usize * 3, 0.0);
            for (x, (indices, horizontal)) in columns.iter().enumerate() {
                for channel in 0..3 {
                    values[x * 3 + channel] = (0..4)
                        .map(|tap| source[indices[tap] * 3 + channel] as f32 * horizontal[tap])
                        .sum();
                }
            }
            *cached = Some(row);
        }
        let taps = indices.map(|row| rows[row % 4].1.as_slice());
        for x in 0..width as usize {
            for channel in 0..3 {
                let sample: f32 = (0..4)
                    .map(|tap| taps[tap][x * 3 + channel] * vertical[tap])
                    .sum();
                let normalized = (sample * rescale_factor - mean[channel]) / std[channel];
                if !normalized.is_finite() {
                    return Err(MediaError::invalid(
                        "cubic normalization produced a non-finite value",
                    ));
                }
                data[(channel * height as usize + y as usize) * width as usize + x] = normalized;
            }
        }
    }
    Ok(NormalizedImage {
        data,
        channels: 3,
        width: width as usize,
        height: height as usize,
    })
}

#[cfg(all(test, feature = "image"))]
mod tests {
    use super::{
        rescale_and_normalize_rgb8, resize_rgb8_bicubic, resize_rgb8_lanczos3, RgbImageView,
    };

    #[test]
    fn image_view_honors_row_stride() {
        let pixels = [255, 0, 0, 9, 9, 9, 0, 255, 0];
        let view = RgbImageView::with_row_stride(&pixels, 1, 2, 6).unwrap();
        let normalized = rescale_and_normalize_rgb8(view, 1.0 / 255.0, [0.5; 3], [0.5; 3]).unwrap();
        assert_eq!(normalized.data(), &[1.0, -1.0, -1.0, 1.0, -1.0, -1.0]);
    }

    #[test]
    fn no_op_resize_tightly_packs_rows() {
        let pixels = [1, 2, 3, 0, 4, 5, 6];
        let view = RgbImageView::with_row_stride(&pixels, 1, 2, 4).unwrap();
        let resized = resize_rgb8_bicubic(view, 1, 2).unwrap();
        assert_eq!(resized.pixels(), &[1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn catmull_rom_and_lanczos3_match_characterized_pixels() {
        let pixels = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
        let view = RgbImageView::packed(&pixels, 2, 2).unwrap();
        let bicubic = resize_rgb8_bicubic(view, 3, 3).unwrap();
        let lanczos = resize_rgb8_lanczos3(view, 3, 3).unwrap();
        assert_eq!(
            bicubic.pixels(),
            [
                255, 0, 0, 127, 127, 0, 0, 255, 0, 127, 0, 127, 128, 128, 128, 128, 255, 128, 0, 0,
                255, 128, 128, 255, 255, 255, 255,
            ]
        );
        assert_eq!(
            lanczos.pixels(),
            [
                255, 0, 0, 128, 128, 0, 0, 255, 0, 128, 0, 128, 128, 128, 128, 128, 255, 128, 0, 0,
                255, 128, 128, 255, 255, 255, 255,
            ]
        );
    }

    #[test]
    fn rejects_invalid_views_resize_and_normalization() {
        assert!(RgbImageView::packed(&[], 0, 1).is_err());
        assert!(RgbImageView::with_row_stride(&[0; 6], 2, 1, 5).is_err());
        assert!(RgbImageView::with_row_stride(&[0; 5], 2, 1, 6).is_err());
        let view = RgbImageView::packed(&[0, 0, 0], 1, 1).unwrap();
        assert!(resize_rgb8_bicubic(view, 0, 1).is_err());
        assert!(rescale_and_normalize_rgb8(view, f32::NAN, [0.0; 3], [1.0; 3]).is_err());
        assert!(rescale_and_normalize_rgb8(view, 1.0, [f32::NAN; 3], [1.0; 3]).is_err());
        assert!(rescale_and_normalize_rgb8(view, 1.0, [0.0; 3], [0.0; 3]).is_err());
    }
}

/// Resizes RGB8 with antialiased cubic interpolation and fixed-point filter weights.
/// The horizontal pass precedes the vertical pass. Each pass rounds and
/// clips its output to RGB8.
pub fn resize_rgb8_antialiased_bicubic(
    image: RgbImageView<'_>,
    width: u32,
    height: u32,
) -> Result<RgbImage, MediaError> {
    resize_antialiased(image, width, height, Kernel::Cubic)
}

#[derive(Clone, Copy)]
enum Kernel {
    Cubic,
    #[cfg(feature = "image")]
    Lanczos3,
}

impl Kernel {
    fn radius(self) -> f64 {
        match self {
            Self::Cubic => 2.0,
            #[cfg(feature = "image")]
            Self::Lanczos3 => 3.0,
        }
    }

    fn weight(self, x: f64) -> f64 {
        match self {
            Self::Cubic if x < 1.0 => ((1.5 * x - 2.5) * x) * x + 1.0,
            Self::Cubic if x < 2.0 => ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0,
            #[cfg(feature = "image")]
            Self::Lanczos3 if x < 3.0 => {
                let sinc = |x: f64| if x == 0.0 { 1.0 } else { libm::sin(x) / x };
                let z = x * std::f64::consts::PI;
                sinc(z) * sinc(z / 3.0)
            }
            _ => 0.0,
        }
    }
}

fn resize_antialiased(
    image: RgbImageView<'_>,
    width: u32,
    height: u32,
    kernel: Kernel,
) -> Result<RgbImage, MediaError> {
    let [source_width, source_height, width, height] =
        [image.width, image.height, width, height].map(|n| n as usize);
    if width == 0 || height == 0 {
        return Err(MediaError::invalid("resize dimensions must be positive"));
    }
    if (width, height) == (source_width, source_height) {
        return Ok(RgbImage {
            pixels: image.packed_pixels(),
            width: width as u32,
            height: height as u32,
        });
    }
    let overflow = || MediaError::invalid("antialiased resize storage overflow");
    let row_bytes = width.checked_mul(3).ok_or_else(overflow)?;
    let output = row_bytes.checked_mul(height).ok_or_else(overflow)?;
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(output).map_err(|_| overflow())?;
    let mut weights = Vec::new();
    let x_bits = weight_bits(kernel, source_width, width, &mut weights);
    let y_bits = weight_bits(kernel, source_height, height, &mut weights);

    // Both passes reuse the largest support found while choosing precision.
    // Quantize once per position and widen the signed taps only in the
    // accumulator. Reducing a very large image can require many taps.
    let mut fixed = Vec::with_capacity(weights.capacity());
    // Keep only the horizontal rows needed by the vertical filter for this strip.
    const STRIP_ROWS: usize = 32;
    let mut horizontal = Vec::new();
    for first in (0..height).step_by(STRIP_ROWS) {
        let end = (first + STRIP_ROWS).min(height);
        let (source_first, source_end) = if height == source_height {
            (first, end)
        } else {
            let from = filter_weights(kernel, source_height, height, first, &mut weights);
            let last = filter_weights(kernel, source_height, height, end - 1, &mut weights);
            (from, last + weights.len())
        };
        let size = (source_end - source_first)
            .checked_mul(row_bytes)
            .ok_or_else(overflow)?;
        horizontal
            .try_reserve_exact(size.saturating_sub(horizontal.len()))
            .map_err(|_| overflow())?;
        horizontal.resize(size, 0);
        if width == source_width {
            for (row, y) in horizontal
                .chunks_exact_mut(row_bytes)
                .zip(source_first..source_end)
            {
                row.copy_from_slice(image.row(y));
            }
        } else {
            for x in 0..width {
                let start = filter_weights(kernel, source_width, width, x, &mut weights);
                quantize_weights(&weights, x_bits, &mut fixed);
                for (row, y) in horizontal
                    .chunks_exact_mut(row_bytes)
                    .zip(source_first..source_end)
                {
                    let source = y * image.row_stride + 3 * start;
                    let samples = &image.pixels[source..source + 3 * weights.len()];
                    row[3 * x..3 * x + 3].copy_from_slice(&filtered_rgb(samples, &fixed, x_bits));
                }
            }
        }
        if height == source_height {
            pixels.extend_from_slice(&horizontal);
            continue;
        }
        for y in first..end {
            let start =
                filter_weights(kernel, source_height, height, y, &mut weights) - source_first;
            quantize_weights(&weights, y_bits, &mut fixed);
            append_filtered_row(
                &mut pixels,
                &horizontal[start * row_bytes..],
                row_bytes,
                &fixed,
                y_bits,
            );
        }
    }
    Ok(RgbImage {
        pixels,
        width: width as u32,
        height: height as u32,
    })
}

fn filtered_rgb(samples: &[u8], weights: &[i16], bits: u32) -> [u8; 3] {
    let mut sums = [1_i64 << (bits - 1); 3];
    for (rgb, &weight) in samples.chunks_exact(3).zip(weights) {
        let coefficient = i64::from(weight);
        for channel in 0..3 {
            sums[channel] += i64::from(rgb[channel]) * coefficient;
        }
    }
    sums.map(|sum| (sum >> bits).clamp(0, 255) as u8)
}

fn append_filtered_row(
    pixels: &mut Vec<u8>,
    source: &[u8],
    row_bytes: usize,
    weights: &[i16],
    bits: u32,
) {
    // Accumulate adjacent channels together so every tap reads contiguous bytes.
    const BLOCK: usize = 64;
    for offset in (0..row_bytes).step_by(BLOCK) {
        let mut sums = [1_i64 << (bits - 1); BLOCK];
        let sums = &mut sums[..(row_bytes - offset).min(BLOCK)];
        for (row, &weight) in source.chunks_exact(row_bytes).zip(weights) {
            let coefficient = i64::from(weight);
            for (sum, &sample) in sums.iter_mut().zip(&row[offset..]) {
                *sum += i64::from(sample) * coefficient;
            }
        }
        pixels.extend(sums.iter().map(|sum| (sum >> bits).clamp(0, 255) as u8));
    }
}

fn filter_weights(
    kernel: Kernel,
    source: usize,
    target: usize,
    position: usize,
    weights: &mut Vec<f64>,
) -> usize {
    let scale = source as f64 / target as f64;
    let support = kernel.radius() * scale.max(1.0);
    let center = scale * (position as f64 + 0.5);
    let start = (center - support + 0.5) as usize;
    let end = ((center + support + 0.5) as usize).min(source);
    let inverse = scale.max(1.0).recip();
    weights.clear();
    // Keep the scratch bound to one axis during both passes.
    weights.reserve_exact(end - start);
    weights.extend((start..end).map(|index| {
        let x = ((index as f64 - center + 0.5) * inverse).abs();
        kernel.weight(x)
    }));
    let sum: f64 = weights.iter().sum();
    for weight in weights {
        *weight /= sum;
    }
    start
}

fn weight_bits(kernel: Kernel, source: usize, target: usize, weights: &mut Vec<f64>) -> u32 {
    let mut peak = 0.0f64;
    for position in 0..target {
        filter_weights(kernel, source, target, position, weights);
        peak = weights.iter().fold(peak, |v, w| v.max(w.abs()));
    }
    // Use the greatest fractional precision that fits the largest signed
    // 16-bit coefficient on this axis.
    (0..22)
        .find(|&bits| (peak * f64::from(1 << (bits + 1))).round() >= 32768.0)
        .unwrap_or(22)
}

fn quantize_weights(weights: &[f64], bits: u32, fixed: &mut Vec<i16>) {
    let scale = f64::from(1 << bits);
    fixed.clear();
    fixed.extend(weights.iter().map(|w| {
        let value = (*w * scale).round();
        debug_assert!(value.abs() <= f64::from(i16::MAX));
        value as i16
    }));
}

#[cfg(test)]
mod preparation_buffer_tests {
    use super::*;
    #[test]
    fn buffer_bounds_include_separable_intermediate_and_identity_copy() {
        assert_eq!(
            rgb_preparation_buffers(10, 20, 5, 4).unwrap(),
            RgbPreparationBuffers {
                normalized_bytes: 240,
                peak_bytes: 1620
            }
        );
        assert_eq!(
            rgb_preparation_buffers(5, 4, 5, 4).unwrap(),
            RgbPreparationBuffers {
                normalized_bytes: 240,
                peak_bytes: 300
            }
        );
        // A small output does not imply small resize workspace for a wide source.
        assert!(
            rgb_preparation_buffers(1_000_000, 1, 1, 1)
                .unwrap()
                .peak_bytes
                > 30_000_000
        );
        assert!(rgb_preparation_buffers(u32::MAX, u32::MAX, u32::MAX, u32::MAX).is_err());
        // A representable output must not admit an unaddressable intermediate Vec.
        assert!(rgb_preparation_buffers(2_000_000_000, 1, 1, 300_000_000).is_err());
        assert!(rgb_preparation_buffers(0, 1, 1, 1).is_err());
    }
}
