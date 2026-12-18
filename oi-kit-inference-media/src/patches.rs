//! Merge-major spatial and temporal packing of host frames.

use crate::{
    image::{
        normalized_byte, resize_for_transform, rgb_preparation_buffers, validate_rgb_normalization,
        NormalizedImage, RgbImage, RgbImageView, RgbResample, RgbTransformPlan,
    },
    MediaError,
};

const BYTE_LEVELS: usize = 256;
const RGB_TABLE_BYTES: u64 = (3 * BYTE_LEVELS * size_of::<f32>()) as u64;

/// Bounds scratch data for packing one temporal group of equally sized RGB8
/// frames. Excludes the borrowed inputs and the final packed tensor.
pub fn rgb8_group_scratch_bytes(
    source_width: u32,
    source_height: u32,
    width: u32,
    height: u32,
    frames: u64,
    resample: RgbResample,
) -> Result<u64, MediaError> {
    if [source_width, source_height, width, height].contains(&0) || frames == 0 {
        return Err(MediaError::invalid("expected nonempty RGB8 group geometry"));
    }
    if (source_width, source_height) == (width, height) {
        return Ok(RGB_TABLE_BYTES);
    }
    let peak = rgb_preparation_buffers(source_width, source_height, width, height)?.peak_bytes;
    let resize_peak = if matches!(
        resample,
        RgbResample::AntialiasedBicubic | RgbResample::Lanczos3
    ) {
        // These filters work horizontally first. Bound either intermediate orientation.
        peak.max(rgb_preparation_buffers(source_height, source_width, height, width)?.peak_bytes)
    } else {
        peak
    };
    let overflow = || MediaError::invalid("RGB8 group size overflow");
    let rgb = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(overflow)?;
    let previous = rgb.checked_mul(frames - 1).ok_or_else(overflow)?;
    // Earlier resized frames stay live during the final resize and packing.
    previous
        .checked_add(resize_peak.max(rgb.checked_add(RGB_TABLE_BYTES).ok_or_else(overflow)?))
        .ok_or_else(overflow)
}

/// Spatial and temporal patch dimensions, independent of model-family policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpatiotemporalPatchSpec {
    /// Side length of a square pixel patch.
    pub patch_size: usize,
    /// Frames stored inside one flattened patch.
    pub temporal_patch_size: usize,
    /// Side length of a contiguous group of spatial patches.
    pub merge_size: usize,
}

/// Packed host patches with explicit flattened-feature and grid geometry.
#[derive(Debug, Clone)]
pub struct PackedPatches {
    values: Vec<f32>,
    shape: [usize; 2],
    grid: [usize; 3],
}

impl PackedPatches {
    /// Row-major `[patches, channels * time * patch_height * patch_width]` values.
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Transfers the packed features in row-major order.
    pub fn into_values(self) -> Vec<f32> {
        self.values
    }

    /// Exact flattened-patch tensor shape.
    pub const fn shape(&self) -> [usize; 2] {
        self.shape
    }

    /// Temporal-group, patch-height and patch-width grid.
    pub const fn grid(&self) -> [usize; 3] {
        self.grid
    }
}

impl SpatiotemporalPatchSpec {
    /// Packs one still image or one already sampled video clip. A still image
    /// fills every temporal slot; an incomplete final group repeats its final
    /// real frame. Input frames retain their order and are never blended.
    /// Resize, normalization, frame sampling and timestamp policy belong to the
    /// caller's processor plan.
    pub fn pack(&self, frames: &[NormalizedImage]) -> Result<PackedPatches, MediaError> {
        let first = frames
            .first()
            .ok_or_else(|| MediaError::invalid("patch packing requires a frame"))?;
        let shape = first.shape();
        if frames.iter().any(|frame| frame.shape() != shape) {
            return Err(MediaError::invalid(
                "frames must have stable spatial dimensions",
            ));
        }
        self.pack_rows(shape, frames.len(), |output, frame, channel, y, x| {
            let start = (channel * shape[1] + y) * shape[2] + x;
            let row = &frames[frame].data()[start..start + self.patch_size];
            if row.iter().any(|value| !value.is_finite()) {
                return Err(MediaError::invalid(
                    "packed frame contains a non-finite sample",
                ));
            }
            output.extend_from_slice(row);
            Ok(())
        })
    }

    /// Resizes one temporal group and normalizes RGB8 samples directly into the
    /// packed buffer. Missing temporal slots repeat the final supplied frame.
    pub fn pack_rgb8_group(
        &self,
        frames: &[RgbImageView<'_>],
        transform: RgbTransformPlan,
    ) -> Result<PackedPatches, MediaError> {
        if frames.is_empty() || frames.len() > self.temporal_patch_size {
            return Err(MediaError::invalid(
                "expected one nonempty temporal patch group",
            ));
        }
        let resized = frames
            .iter()
            .map(|&frame| resize_for_transform(frame, transform))
            .collect::<Result<Vec<_>, _>>()?;
        validate_rgb_normalization(transform.rescale, transform.mean, transform.std)?;
        let mut tables = Vec::with_capacity(3 * BYTE_LEVELS);
        for channel in 0..3 {
            tables.extend((0..=u8::MAX).map(|byte| {
                normalized_byte(
                    byte,
                    transform.rescale,
                    transform.mean[channel],
                    transform.std[channel],
                )
            }));
        }
        let (channels, _) = tables.as_chunks::<BYTE_LEVELS>();
        let packed = self.pack_rows(
            [3, transform.height, transform.width],
            frames.len(),
            |output, frame, channel, y, x| {
                let pixels = resized[frame]
                    .as_ref()
                    .map_or(frames[frame], RgbImage::as_view);
                let bytes = &pixels.row(y)[3 * x..3 * (x + self.patch_size)];
                let table = &channels[channel];
                output.extend(
                    bytes
                        .chunks_exact(3)
                        .map(|rgb| table[usize::from(rgb[channel])]),
                );
                Ok(())
            },
        )?;
        // Extreme, finite normalization parameters can overflow for only some
        // byte values. Reject an overflow only when that sample occurs.
        if tables.iter().any(|v| !v.is_finite()) && packed.values.iter().any(|v| !v.is_finite()) {
            return Err(MediaError::invalid(
                "image normalization produced a non-finite value",
            ));
        }
        Ok(packed)
    }

    fn pack_rows(
        &self,
        [channels, height, width]: [usize; 3],
        frame_count: usize,
        mut append_row: impl FnMut(&mut Vec<f32>, usize, usize, usize, usize) -> Result<(), MediaError>,
    ) -> Result<PackedPatches, MediaError> {
        if self.patch_size == 0 || self.temporal_patch_size == 0 || self.merge_size == 0 {
            return Err(MediaError::invalid("patch dimensions must be positive"));
        }
        let factor = self
            .patch_size
            .checked_mul(self.merge_size)
            .ok_or_else(|| MediaError::invalid("patch merge factor overflow"))?;
        if height == 0 || width == 0 || height % factor != 0 || width % factor != 0 {
            return Err(MediaError::invalid(
                "frames must have stable, merge-divisible spatial dimensions",
            ));
        }
        let grid_t = frame_count.div_ceil(self.temporal_patch_size);
        let grid_h = height / self.patch_size;
        let grid_w = width / self.patch_size;
        let patches = grid_t
            .checked_mul(grid_h)
            .and_then(|n| n.checked_mul(grid_w))
            .ok_or_else(|| MediaError::invalid("patch count overflow"))?;
        let features = channels
            .checked_mul(self.temporal_patch_size)
            .and_then(|n| n.checked_mul(self.patch_size))
            .and_then(|n| n.checked_mul(self.patch_size))
            .ok_or_else(|| MediaError::invalid("patch feature width overflow"))?;
        let count = patches
            .checked_mul(features)
            .filter(|n| *n <= isize::MAX as usize / std::mem::size_of::<f32>())
            .ok_or_else(|| MediaError::invalid("packed patch payload overflow"))?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|e| MediaError::invalid(format!("cannot allocate packed patches: {e}")))?;
        for time in 0..grid_t {
            let start = time * self.temporal_patch_size;
            let real = (frame_count - start).min(self.temporal_patch_size);
            for group_y in 0..grid_h / self.merge_size {
                for group_x in 0..grid_w / self.merge_size {
                    for inner_y in 0..self.merge_size {
                        for inner_x in 0..self.merge_size {
                            let y = (group_y * self.merge_size + inner_y) * self.patch_size;
                            let x = (group_x * self.merge_size + inner_x) * self.patch_size;
                            for channel in 0..channels {
                                for index in start..start + real {
                                    for dy in 0..self.patch_size {
                                        append_row(&mut values, index, channel, y + dy, x)?;
                                    }
                                }
                                for _ in real..self.temporal_patch_size {
                                    let last = values.len() - self.patch_size * self.patch_size;
                                    values.extend_from_within(last..);
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(PackedPatches {
            values,
            shape: [patches, features],
            grid: [grid_t, grid_h, grid_w],
        })
    }
}
