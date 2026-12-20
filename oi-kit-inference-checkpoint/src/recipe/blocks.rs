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
        let invalid =
            || StoreError::InvalidPreparation("invalid packed matrix or companion".into());
        let meta = inputs
            .iter()
            .map(|x| x.infer(source).map_err(|_| invalid()))
            .collect::<Result<Vec<_>, _>>()?;
        let output = self.infer(&meta).map_err(|_| invalid())?;
        let size = usize::try_from(output.byte_len()).map_err(|_| invalid())?;
        let data = inputs
            .iter()
            .zip(&meta)
            .map(|(input, metadata)| {
                let mut bytes = Vec::with_capacity(
                    usize::try_from(metadata.byte_len()).map_err(|_| invalid())?,
                );
                fn read(
                    x: &Recipe,
                    source: &dyn CheckpointSource,
                    bytes: &mut Vec<u8>,
                ) -> Result<(), StoreError> {
                    match x {
                        Recipe::Source { key, selection } => {
                            let lease = source.acquire_lease(TensorReadRequest {
                                key: key.clone(),
                                selection: selection.clone(),
                                policy: ReadPolicy::RequireBounded,
                            })?;
                            bytes.extend_from_slice(lease.encoded_bytes().ok_or_else(|| {
                                StoreError::InvalidPreparation(
                                    "expected addressable packed matrix".into(),
                                )
                            })?);
                        }
                        Recipe::Concatenate { axis: 0, inputs }
                        | Recipe::Stack { axis: 0, inputs } => {
                            for child in inputs {
                                read(child, source, bytes)?;
                            }
                        }
                        Recipe::Reshape { input, .. } => read(input, source, bytes)?,
                        _ => {
                            return Err(StoreError::InvalidPreparation(
                                "expected row-local packed matrix operands".into(),
                            ))
                        }
                    }
                    Ok(())
                }
                read(input, source, &mut bytes)?;
                if bytes.len() as u64 != metadata.byte_len() {
                    return Err(invalid());
                }
                Ok(bytes)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let half_at =
            |i: usize, j: usize| f16::from_le_bytes([data[i][2 * j], data[i][2 * j + 1]]).to_f32();
        let global = if self == Self::NvFp4 {
            f32::from_le_bytes(data[2].as_slice().try_into().map_err(|_| invalid())?)
        } else {
            1.0
        };
        if !global.is_finite() || global <= 0. {
            return Err(invalid());
        }
        let mut bytes = Vec::with_capacity(size);
        for (i, group) in data[0]
            .chunks_exact(self.group() / self.per_byte())
            .enumerate()
        {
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
            for &b in group {
                for lane in 0..self.per_byte() {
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
                    let rounded = bf16::from_f32(value);
                    if !rounded.is_finite() {
                        return Err(invalid());
                    }
                    bytes.extend_from_slice(&rounded.to_le_bytes());
                }
            }
        }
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
}
