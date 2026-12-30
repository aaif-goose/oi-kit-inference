//! Row-local packed matrix decoding. Only selected source rows are acquired.
use super::{DerivedWeightRecipe as Recipe, RecipeDtype as D, RecipeError, RecipeMetadata};
use crate::store::{
    CheckpointLease, CheckpointSource, EncodedTensorLease, MemoryWeightStore, ReadPolicy,
    StoreError, TensorReadRequest, TensorSelection,
};
use half::{bf16, f16};

/// Weight values and their input-axis group scale conventions.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum BlockEncoding {
    /// Unsigned nibbles with an additive fractional zero point before scaling.
    Fractional4,
    /// Unsigned nibbles with an additive minimum after scaling.
    Affine4,
    /// Two's-complement bytes with a shared FP16 scale.
    Symmetric8,
    /// E2M1 nibbles with E4M3 block scales and a global F32 multiplier.
    NvFp4,
    /// E4M3 bytes with power-of-two E8M0 scales.
    MxFp8,
}

type ProjectionRows = ([usize; 3], Vec<u8>);

impl Recipe {
    /// Retain the encoded rows of a projection, including a column shard
    /// trimmed to a subrange of the enclosing fractional groups.
    pub fn projection_rows(
        &self,
        source: &dyn CheckpointSource,
    ) -> Result<Option<ProjectionRows>, StoreError> {
        let (input, start, end) = match self {
            Self::DecodeBlocks { format, inputs } => return format.projection_rows(inputs, source),
            Self::Select {
                input,
                selection:
                    TensorSelection::Range {
                        axis: 1,
                        start,
                        end,
                    },
            } => (input.as_ref(), *start, *end),
            _ => return Ok(None),
        };
        let Self::DecodeBlocks {
            format: BlockEncoding::Fractional4,
            inputs,
        } = input
        else {
            return Ok(None);
        };
        // Choose the largest subdivision shared by the two boundaries.
        // Each subpacket carries the original scale and zero point, so no
        // new quantization or cross-rank reads are needed at execution.
        let Some(width) = [128, 64, 32]
            .into_iter()
            .find(|&n| start.is_multiple_of(n) && end.is_multiple_of(n))
        else {
            return Ok(None);
        };
        let invalid =
            || StoreError::InvalidPreparation("invalid fractional projection range".into());
        let ([rows, groups, packet], bytes) = BlockEncoding::Fractional4
            .projection_rows(inputs, source)?
            .ok_or_else(invalid)?;
        if start >= end || end > groups.checked_mul(256).ok_or_else(invalid)? {
            return Err(invalid());
        }
        let shape = [rows, (end - start) / width, width / 2 + 4];
        let size = shape
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .ok_or_else(invalid)?;
        let mut selected = Vec::with_capacity(size);
        for row in bytes.chunks_exact(groups * packet) {
            for column in (start..end).step_by(width) {
                let base = column / 256 * packet;
                let codes = base + column % 256 / 2;
                selected.extend_from_slice(&row[codes..codes + width / 2]);
                selected.extend_from_slice(&row[base + 128..base + packet]);
            }
        }
        Ok(Some((shape, selected)))
    }
}

impl BlockEncoding {
    pub(super) fn group(self) -> usize {
        match self {
            Self::Fractional4 => 256,
            Self::NvFp4 => 16,
            _ => 32,
        }
    }

    pub(super) fn per_byte(self) -> usize {
        match self {
            Self::Symmetric8 | Self::MxFp8 => 1,
            _ => 2,
        }
    }

    pub(super) fn infer(self, inputs: &[RecipeMetadata]) -> Result<RecipeMetadata, RecipeError> {
        let invalid = RecipeError::InvalidBlockEncoding;
        let [weight, scale, extra @ ..] = inputs else {
            return Err(invalid);
        };
        let &[rows, packed] = weight.shape() else {
            return Err(invalid);
        };
        let columns = packed
            .checked_mul(self.per_byte())
            .ok_or(RecipeError::InvalidBlockEncoding)?;
        let (w, s) = match self {
            Self::Symmetric8 => (D::I8, D::F16),
            Self::MxFp8 => (D::F8E4M3, D::U8),
            Self::NvFp4 => (D::U8, D::F8E4M3),
            _ => (D::U8, D::F16),
        };
        let valid = match (self, extra) {
            (Self::Fractional4 | Self::Affine4, [offset]) => offset == scale,
            (Self::NvFp4, [global]) => {
                global.dtype() == &D::F32 && matches!(global.shape(), [] | [1])
            }
            (Self::Symmetric8 | Self::MxFp8, []) => true,
            _ => false,
        };
        if !valid
            || rows == 0
            || columns == 0
            || !columns.is_multiple_of(self.group())
            || weight.dtype() != &w
            || scale.dtype() != &s
            || scale.shape() != [rows, columns / self.group()]
        {
            return Err(invalid);
        }
        super::metadata_for(vec![rows, columns], D::BF16)
    }

    /// Converts a bounded matrix selection to BF16, retaining the numerical order
    /// of scale and offset arithmetic. Encoded operands never enter native storage.
    pub fn decode(
        self,
        inputs: &[Recipe],
        source: &dyn CheckpointSource,
    ) -> Result<CheckpointLease, StoreError> {
        let (meta, output) = self.metadata(inputs, source)?;
        let size = usize::try_from(output.byte_len()).map_err(|_| {
            StoreError::InvalidPreparation("decoded matrix exceeds address space".into())
        })?;
        let mut bytes = vec![0; size];
        self.write(inputs, source, &meta, &mut bytes, false)?;
        let key = "decoded.weight".to_owned();
        MemoryWeightStore::from_safetensors([(
            key.clone(),
            safetensors::Dtype::BF16,
            output.shape().to_vec(),
            bytes,
        )])?
        .acquire_lease(TensorReadRequest {
            key,
            selection: TensorSelection::Full,
            policy: ReadPolicy::RequireBounded,
        })
    }

    /// Initializes exactly one selected BF16 matrix in caller-owned storage.
    /// The caller must discard the entire destination on a decoding failure.
    pub fn decode_into(
        self,
        inputs: &[Recipe],
        source: &dyn CheckpointSource,
        bytes: &mut [u8],
    ) -> Result<(), StoreError> {
        let (meta, output) = self.metadata(inputs, source)?;
        if usize::try_from(output.byte_len()).ok() != Some(bytes.len()) {
            return Err(StoreError::InvalidPreparation(
                "incorrect decoded matrix extent".into(),
            ));
        }
        self.write(inputs, source, &meta, bytes, false)
    }

    /// Reorders complete four-bit projection groups into self-contained
    /// rows. Each group stores its original low-nibble-first codes and
    /// either the two binary16 companions or the combined FP32 scale.
    /// No decoded matrix is allocated. Other formats retain dense lowering.
    pub fn projection_rows(
        self,
        inputs: &[Recipe],
        source: &dyn CheckpointSource,
    ) -> Result<Option<ProjectionRows>, StoreError> {
        if !matches!(self, Self::Fractional4 | Self::NvFp4) {
            return Ok(None);
        }
        let (meta, output) = self.metadata(inputs, source)?;
        let shape = [
            output.shape[0],
            output.shape[1] / self.group(),
            self.group() / 2 + 4,
        ];
        let size = shape
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .ok_or_else(|| {
                StoreError::InvalidPreparation("packed projection size overflow".into())
            })?;
        let mut bytes = vec![0; size];
        self.write(inputs, source, &meta, &mut bytes, true)?;
        Ok(Some((shape, bytes)))
    }

    /// Logical BF16 matrix geometry for validated packed projection rows.
    pub fn projection_shape(shape: &[usize]) -> Option<[usize; 2]> {
        let &[rows, groups, size] = shape else {
            return None;
        };
        if rows == 0 || groups == 0 || !matches!(size, 132 | 68 | 36 | 20 | 12) {
            return None;
        }
        Some([rows, groups.checked_mul((size - 4) * 2)?])
    }

    /// Decode a bounded projection tile in stored row order. Values round
    /// once to BF16 before widening into FP32 multiplication operands.
    pub fn projection_tile(
        group_bytes: usize,
        bytes: &[u8],
        output: &mut [f32],
    ) -> Result<(), StoreError> {
        let invalid = || StoreError::InvalidPreparation("invalid projection tile".into());
        if !matches!(group_bytes, 132 | 68 | 36 | 20 | 12)
            || !bytes.len().is_multiple_of(group_bytes)
        {
            return Err(invalid());
        }
        let width = (group_bytes - 4) * 2;
        if (bytes.len() / group_bytes).checked_mul(width) != Some(output.len()) {
            return Err(invalid());
        }
        for (src, dst) in bytes
            .chunks_exact(group_bytes)
            .zip(output.chunks_exact_mut(width))
        {
            let (codes, meta) = src.split_at(group_bytes - 4);
            let (format, scale, offset) = if group_bytes != 12 {
                (
                    Self::Fractional4,
                    f16::from_le_bytes([meta[0], meta[1]]).to_f32(),
                    f16::from_le_bytes([meta[2], meta[3]]).to_f32(),
                )
            } else {
                (
                    Self::NvFp4,
                    f32::from_le_bytes(meta.try_into().map_err(|_| invalid())?),
                    0.,
                )
            };
            for (&b, pair) in codes.iter().zip(dst.chunks_exact_mut(2)) {
                pair[0] = format.value(b, 0, scale, offset).to_f32();
                pair[1] = format.value(b, 1, scale, offset).to_f32();
            }
        }
        Ok(())
    }

    fn metadata(
        self,
        inputs: &[Recipe],
        source: &dyn CheckpointSource,
    ) -> Result<(Vec<RecipeMetadata>, RecipeMetadata), StoreError> {
        let invalid =
            || StoreError::InvalidPreparation("invalid packed matrix or companion".into());
        let meta = inputs
            .iter()
            .map(|x| x.infer(source).map_err(|_| invalid()))
            .collect::<Result<Vec<_>, _>>()?;
        let output = self.infer(&meta).map_err(|_| invalid())?;
        Ok((meta, output))
    }

    #[inline]
    fn value(self, b: u8, lane: usize, scale: f32, offset: f32) -> bf16 {
        let q = (b >> (4 * lane)) & 15;
        let value = match self {
            Self::Fractional4 => (f32::from(q) + offset) * scale,
            Self::Affine4 => f32::from(q) * scale + offset,
            Self::Symmetric8 => f32::from(b as i8) * scale,
            Self::MxFp8 => crate::fp8::decode_e4m3(b) * scale,
            Self::NvFp4 => {
                let magnitude = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][usize::from(q & 7)];
                (if q & 8 == 0 { magnitude } else { -magnitude }) * scale
            }
        };
        bf16::from_f32(value)
    }

    fn write(
        self,
        inputs: &[Recipe],
        source: &dyn CheckpointSource,
        meta: &[RecipeMetadata],
        bytes: &mut [u8],
        retain_codes: bool,
    ) -> Result<(), StoreError> {
        let invalid =
            || StoreError::InvalidPreparation("invalid packed matrix or companion".into());
        let operands = inputs
            .iter()
            .zip(meta)
            .map(|(input, metadata)| {
                let size = usize::try_from(metadata.byte_len()).map_err(|_| invalid())?;
                let operand = Operand::read(input, source, size)?;
                if operand.bytes()?.len() != size {
                    return Err(invalid());
                }
                Ok(operand)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let data = operands
            .iter()
            .map(Operand::bytes)
            .collect::<Result<Vec<_>, _>>()?;
        let half_at =
            |i: usize, j: usize| f16::from_le_bytes([data[i][2 * j], data[i][2 * j + 1]]).to_f32();
        let global = if self == Self::NvFp4 {
            f32::from_le_bytes(data[2].try_into().map_err(|_| invalid())?)
        } else {
            1.0
        };
        if !global.is_finite() || global <= 0. {
            return Err(invalid());
        }
        let packed = self.group() / self.per_byte();
        let decoded = if retain_codes {
            packed + 4
        } else {
            self.group() * 2
        };
        let decode = |(i, output): (usize, &mut [u8])| -> Result<(), StoreError> {
            let group = &data[0][i * packed..(i + 1) * packed];
            let scale = match self {
                Self::NvFp4 => crate::fp8::decode_e4m3(data[1][i]) * global,
                Self::MxFp8 => 2.0_f32.powi(i32::from(data[1][i]) - 127),
                _ => half_at(1, i),
            };
            let offset = if matches!(self, Self::Affine4 | Self::Fractional4) {
                half_at(2, i)
            } else {
                0.
            };
            if !scale.is_finite() || !offset.is_finite() {
                return Err(invalid());
            }
            if retain_codes {
                // Preserve admission of finite BF16 values even though
                // the projection performs the actual conversion later.
                for &b in group {
                    if !(0..2).all(|lane| self.value(b, lane, scale, offset).is_finite()) {
                        return Err(invalid());
                    }
                }
                output[..packed].copy_from_slice(group);
                if self == Self::Fractional4 {
                    output[packed..packed + 2].copy_from_slice(&data[1][2 * i..2 * i + 2]);
                    output[packed + 2..].copy_from_slice(&data[2][2 * i..2 * i + 2]);
                } else {
                    output[packed..].copy_from_slice(&scale.to_le_bytes());
                }
                return Ok(());
            }
            for (&b, pair) in group
                .iter()
                .zip(output.chunks_exact_mut(2 * self.per_byte()))
            {
                for lane in 0..self.per_byte() {
                    let rounded = self.value(b, lane, scale, offset);
                    if !rounded.is_finite() {
                        return Err(invalid());
                    }
                    pair[2 * lane..2 * lane + 2].copy_from_slice(&rounded.to_le_bytes());
                }
            }
            Ok(())
        };
        // Disjoint output groups use the same scale index as their source.
        // Bound each task to at least 256 KiB of work, with no worker-local
        // matrix copies. Small tensors and non-Unix hosts decode serially.
        #[cfg(unix)]
        if bytes.len() >= 4 * 1024 * 1024 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            bytes
                .par_chunks_exact_mut(decoded)
                .enumerate()
                .with_min_len(256 * 1024 / decoded)
                .try_for_each(decode)?;
        } else {
            bytes
                .chunks_exact_mut(decoded)
                .enumerate()
                .try_for_each(decode)?;
        }
        #[cfg(not(unix))]
        bytes
            .chunks_exact_mut(decoded)
            .enumerate()
            .try_for_each(decode)?;
        Ok(())
    }
}

/// Borrow a single bounded span directly. A non-contiguous partition needs
/// one assembled operand, with only one additional leaf lease live at a time.
#[allow(
    clippy::large_enum_variant,
    reason = "Keep direct lease reads allocation-free"
)]
enum Operand {
    Direct(CheckpointLease),
    Joined(Vec<u8>),
}

impl Operand {
    fn bytes(&self) -> Result<&[u8], StoreError> {
        match self {
            Self::Direct(lease) => lease.encoded_bytes().ok_or_else(|| {
                StoreError::InvalidPreparation("expected addressable packed matrix".into())
            }),
            Self::Joined(bytes) => Ok(bytes),
        }
    }

    fn acquire(
        source: &dyn CheckpointSource,
        key: &str,
        selection: &TensorSelection,
    ) -> Result<Self, StoreError> {
        Ok(Self::Direct(source.acquire_lease(TensorReadRequest {
            key: key.to_owned(),
            selection: selection.clone(),
            policy: ReadPolicy::RequireBounded,
        })?))
    }

    fn read(
        input: &Recipe,
        source: &dyn CheckpointSource,
        size: usize,
    ) -> Result<Self, StoreError> {
        match input {
            Recipe::Source { key, selection } => Self::acquire(source, key, selection),
            Recipe::Reshape { input, .. } => Self::read(input, source, size),
            _ => {
                let mut bytes = Vec::with_capacity(size);
                Self::append(input, source, &mut bytes)?;
                Ok(Self::Joined(bytes))
            }
        }
    }

    fn append(
        input: &Recipe,
        source: &dyn CheckpointSource,
        bytes: &mut Vec<u8>,
    ) -> Result<(), StoreError> {
        match input {
            Recipe::Source { key, selection } => {
                bytes.extend_from_slice(Self::acquire(source, key, selection)?.bytes()?)
            }
            Recipe::Concatenate { axis: 0, inputs } | Recipe::Stack { axis: 0, inputs } => {
                for child in inputs {
                    Self::append(child, source, bytes)?;
                }
            }
            Recipe::Reshape { input, .. } => Self::append(input, source, bytes)?,
            _ => {
                return Err(StoreError::InvalidPreparation(
                    "expected row-local packed matrix operands".into(),
                ))
            }
        }
        Ok(())
    }
}
