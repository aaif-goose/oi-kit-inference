//! Checkpoint parameters materialized on a ROCm device.
//!
//! Encoded bytes are copied into the device's pinned staging pool and their
//! upload is enqueued on the materialization context's stream; nothing waits
//! for the upload. The host blocks only while the staging pool is at its cap
//! (flow control that bounds pinned memory), so a source lease is released
//! as soon as its bytes are staged. Work on another stream that reads a
//! materialized weight must be ordered after the weight's upload.
//!
//! SafeTensors and dense GGUF tensors keep their stored dtype. Block-quantized
//! GGUF tensors are kept packed in the formats this backend has device
//! kernels for, and refused as `Unsupported` in the others while their
//! sources are validated (see `quantized`). Recipes over dense sources run
//! on the device except for tensor-scale E4M3 expansion,
//! which reads the encoded bytes and any scalar multiplier on the host.
//!
//! Recipes over packed blocks run on the device over the encoded rows
//! (`[rows, row bytes]` of U8) when they only move whole blocks: selections,
//! reshapes, transposes that keep the innermost axis, concatenation and
//! stacking, over sources of one format kept packed. Their result is a
//! packed matrix of that format, so memory equals its encoded size. Any
//! other recipe over packed blocks (a cast, a byte view, arithmetic, a move
//! that splits a block, or mixed formats) is refused as unsupported, and
//! blocks of a format without a device kernel are refused as sources are.
//! Sources a prepared checkpoint decoded to F32 are dense.

use oi_kit_inference_checkpoint::{
    lowering::WeightLoweringDescriptor,
    recipe::{DerivedWeightRecipe, RecipeCatalog, RecipeDtype},
    store::{CheckpointLease, CheckpointSource, EncodedTensorLease, StoreError, TensorSelection},
    Endian, GgmlType, LinearFormat, SourceTensorEncoding, StoredDtype,
};
use oi_kit_inference_core::{
    checkpoint_mechanisms::{
        bounded_quantization::BoundedQuantizationBackend,
        recipe_execution::{self, RecipeExecution},
        CheckpointParameterBackend, ExactParameterMaterializer, ParameterBindingTarget,
        ParameterReadInput, ParameterReadScope,
    },
    residency::parameter_binding::WeightBinding,
    BackendFailure,
};
use oi_kit_inference_nn::{Error, Index, ParameterStorageLayout, Tensor};
use saferocm::{Array, BinaryOp, DType, Scalar};

use crate::{
    error::{invalid, unsupported},
    quantized::{decodes, load_blocks, refuse_blocks},
    tensor::{dims, native, wrap, Encoding},
    RocmContext, RocmNeuralBackend, RocmTensor,
};

/// The device dtype holding values of a checkpoint scalar type. Encoded
/// 8-bit floats and packed F4 pairs are kept as their bytes.
fn native_dtype(dtype: &RecipeDtype) -> Result<DType, Error> {
    match dtype {
        RecipeDtype::F16 => Ok(DType::F16),
        RecipeDtype::BF16 => Ok(DType::BF16),
        RecipeDtype::F32 => Ok(DType::F32),
        RecipeDtype::F64 => Ok(DType::F64),
        RecipeDtype::I16 => Ok(DType::I16),
        RecipeDtype::I32 => Ok(DType::I32),
        RecipeDtype::I64 => Ok(DType::I64),
        RecipeDtype::U8 | RecipeDtype::F8E4M3 | RecipeDtype::F8E8M0 | RecipeDtype::F4 => {
            Ok(DType::U8)
        }
        RecipeDtype::U32 => Ok(DType::U32),
        _ => Err(unsupported(format!(
            "the ROCm backend does not load checkpoint scalar type {dtype:?}"
        ))),
    }
}

fn recipe_dtype(dtype: DType) -> Option<RecipeDtype> {
    Some(match dtype {
        DType::F16 => RecipeDtype::F16,
        DType::BF16 => RecipeDtype::BF16,
        DType::F32 => RecipeDtype::F32,
        DType::F64 => RecipeDtype::F64,
        DType::I16 => RecipeDtype::I16,
        DType::I32 => RecipeDtype::I32,
        DType::I64 => RecipeDtype::I64,
        DType::U8 => RecipeDtype::U8,
        DType::U32 => RecipeDtype::U32,
        _ => return None,
    })
}

fn checked_shape(shape: &[usize]) -> Result<Vec<i32>, Error> {
    shape
        .iter()
        .map(|&dim| {
            i32::try_from(dim).map_err(|_| invalid(format!("checkpoint extent {dim} exceeds i32")))
        })
        .collect()
}

/// The device dtype and shape holding `len` bytes, the row-major payload of
/// `shape` elements of `dtype`.
fn byte_layout(
    len: usize,
    dtype: &RecipeDtype,
    shape: &[usize],
) -> Result<(DType, Vec<i32>), Error> {
    if cfg!(target_endian = "big") {
        return Err(unsupported(
            "checkpoint byte import requires a little-endian host",
        ));
    }
    let mut shape = checked_shape(shape)?;
    if *dtype == RecipeDtype::F4 {
        let last = shape
            .last_mut()
            .filter(|width| **width > 0 && **width % 2 == 0)
            .ok_or_else(|| invalid("F4 source rows require full bytes"))?;
        *last /= 2;
    }
    let native_dtype = native_dtype(dtype)?;
    let expected = shape.iter().try_fold(native_dtype.size(), |length, &dim| {
        length.checked_mul(dim as usize)
    });
    if expected != Some(len) {
        return Err(invalid(
            "checkpoint byte extent differs from its shape and dtype",
        ));
    }
    Ok((native_dtype, shape))
}

/// A new device tensor holding `bytes`, the row-major payload of `shape`
/// elements of `dtype`. The upload is enqueued, not awaited.
fn upload(
    bytes: &[u8],
    dtype: &RecipeDtype,
    shape: &[usize],
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    let (native_dtype, shape) = byte_layout(bytes.len(), dtype, shape)?;
    wrap(
        Array::from_bytes(context.stream(), native_dtype, &dims(&shape)?, bytes),
        context,
        "upload checkpoint tensor",
    )
}

/// The values of one parameter in page-locked host memory, laid out as the
/// device array that holds them.
pub(crate) struct HostParameter {
    pub(crate) bytes: saferocm::PinnedBuffer,
    pub(crate) dtype: DType,
    pub(crate) shape: Vec<i32>,
    pub(crate) encoding: Option<Encoding>,
}

/// Page-locked memory of `len` bytes on `context`'s device.
fn pinned(len: usize, context: &RocmContext) -> Result<saferocm::PinnedBuffer, Error> {
    saferocm::PinnedBuffer::new(context.device(), len)
        .map_err(native(context, "allocate host parameter"))
}

/// Copies one acquired source selection into page-locked host memory,
/// GGUF blocks as their packed rows, without touching the device.
pub(crate) fn host_import(
    lease: CheckpointLease,
    context: &RocmContext,
) -> Result<HostParameter, Error> {
    use oi_kit_inference_gguf::{ConvertedTensor, DenseDtype};
    let copy = |source: &[u8], dtype: &RecipeDtype, shape: &[usize]| {
        let (dtype, shape) = byte_layout(source.len(), dtype, shape)?;
        let mut bytes = pinned(source.len(), context)?;
        bytes
            .as_mut_slice()
            .map_err(native(context, "write host parameter"))?
            .copy_from_slice(source);
        Ok::<_, Error>(HostParameter {
            bytes,
            dtype,
            shape,
            encoding: None,
        })
    };
    let CheckpointLease::Gguf(lease) = lease else {
        let bytes = lease
            .encoded_bytes()
            .ok_or_else(|| invalid("checkpoint lease did not expose an encoded byte span"))?;
        return copy(
            bytes,
            &lease.metadata().stored_dtype.clone().into(),
            lease.output_shape(),
        );
    };
    if !lease.selection_is_materialized() {
        return Err(invalid(
            "GGUF read did not realize the selected tensor view",
        ));
    }
    let (_, _, converted) = lease
        .materialize_portable()
        .map_err(Error::from)?
        .into_parts();
    let stored: RecipeDtype = lease.metadata().stored_dtype.clone().into();
    match converted {
        ConvertedTensor::Dense(value) => {
            let dtype = match value.dtype {
                DenseDtype::F32 => RecipeDtype::F32,
                DenseDtype::F16 => RecipeDtype::F16,
                DenseDtype::Bf16 => RecipeDtype::BF16,
                DenseDtype::I32 => RecipeDtype::I32,
                other => {
                    return Err(unsupported(format!(
                        "the ROCm backend does not load dense GGUF {other:?}"
                    )))
                }
            };
            let shape = value
                .shape
                .iter()
                .map(|&dim| usize::try_from(dim))
                .collect::<Result<Vec<_>, _>>()
                .map_err(Error::from)?;
            if shape != lease.output_shape() || dtype != stored {
                return Err(invalid(
                    "GGUF parameter differs from its admitted shape or dtype",
                ));
            }
            copy(&value.data, &dtype, &shape)
        }
        ConvertedTensor::IQuant(value) => {
            let packed = value
                .packed_shape()
                .map_err(Error::other_source)?
                .into_iter()
                .map(usize::try_from)
                .collect::<Result<Vec<_>, _>>()
                .map_err(Error::other_source)?;
            if packed != lease.output_shape() || stored != RecipeDtype::U8 {
                return Err(invalid(
                    "GGUF blocks differ from their admitted packed shape",
                ));
            }
            let shape = crate::quantized::packed_host_layout(&value)?;
            let mut bytes = pinned(value.data.len(), context)?;
            bytes
                .as_mut_slice()
                .map_err(native(context, "write host parameter"))?
                .copy_from_slice(&value.data);
            Ok(HostParameter {
                bytes,
                dtype: DType::U8,
                shape,
                encoding: Some(Encoding::Gguf(value.ggml_type)),
            })
        }
        _ => Err(unsupported(
            "the ROCm backend does not load converted affine or MXFP4 GGUF words",
        )),
    }
}

/// The block format of source `key` when the catalog hands it out as GGUF
/// blocks (`[rows, row bytes]` of U8), not decoded by a prepared checkpoint.
/// A source this backend does not load is refused as `validate_source`
/// refuses it.
fn packed_source(
    key: &str,
    catalog: &(impl RecipeCatalog + ?Sized),
    encoding: &impl Fn(&str) -> Result<SourceTensorEncoding, StoreError>,
) -> Result<Option<GgmlType>, Error> {
    let encoding = encoding(key).map_err(Error::from)?;
    validate_source(encoding.clone())?;
    match encoding {
        SourceTensorEncoding::Gguf { ggml_type, endian }
            if is_gguf_blocks(&SourceTensorEncoding::Gguf { ggml_type, endian })
                && catalog
                    .tensor_metadata(key)
                    .map_err(Error::from)?
                    .stored_dtype
                    == StoredDtype::U8 =>
        {
            Ok(Some(ggml_type))
        }
        _ => Ok(None),
    }
}

/// The block format of `recipe`'s output when it reads packed GGUF blocks:
/// a source of blocks, or a recipe over blocks of one format kept packed on
/// the device that moves whole blocks only. `None` for recipes over dense
/// sources; any other recipe over packed blocks is unsupported.
fn recipe_blocks(
    recipe: &DerivedWeightRecipe,
    catalog: &(impl RecipeCatalog + ?Sized),
    encoding: &impl Fn(&str) -> Result<SourceTensorEncoding, StoreError>,
) -> Result<Option<GgmlType>, Error> {
    let mut formats = Vec::new();
    let mut dense = false;
    for key in recipe.source_keys() {
        match packed_source(key, catalog, encoding)? {
            Some(format) => formats.push(format),
            None => dense = true,
        }
    }
    let Some(&format) = formats.first() else {
        return Ok(None);
    };
    if let DerivedWeightRecipe::Source { .. } = recipe {
        return Ok(Some(format));
    }
    if dense || formats.iter().any(|&other| other != format) {
        return Err(unsupported(
            "the ROCm backend combines GGUF blocks only with blocks of the same format",
        ));
    }
    let block_bytes = crate::quantized::device_format(format)
        .map(|device| device.block_bytes())
        .ok_or_else(|| crate::quantized::refuse_decoded(format))?;
    whole_blocks(recipe, catalog, block_bytes)?;
    let shape = recipe
        .infer(catalog)
        .map_err(Error::invalid_input_source)?
        .shape()
        .to_vec();
    if crate::quantized::packed_columns(format, *shape.last().unwrap_or(&0)).is_none()
        || shape.len() != 2
    {
        return Err(unsupported(format!(
            "a recipe over {format:?} blocks must yield a matrix of whole blocks, not {shape:?} bytes"
        )));
    }
    Ok(Some(format))
}

/// Checks that every innermost row of `recipe`'s output (encoded bytes) is a
/// sequence of whole source blocks of `block_bytes` starting at multiples of
/// `block_bytes`. Holding for every operand, it holds after selections whose
/// innermost bounds are block-aligned, reshapes to an innermost extent of
/// whole blocks (row-major order keeps blocks at flat multiples of the block
/// size), transposes that keep the innermost axis, concatenation, and
/// stacking along an outer axis.
fn whole_blocks(
    recipe: &DerivedWeightRecipe,
    catalog: &(impl RecipeCatalog + ?Sized),
    block_bytes: usize,
) -> Result<(), Error> {
    let aligned = |value: usize| value.is_multiple_of(block_bytes);
    let rank = |node: &DerivedWeightRecipe| {
        node.infer(catalog)
            .map(|metadata| metadata.shape().len())
            .map_err(Error::invalid_input_source)
    };
    let selection = |selection: &TensorSelection, rank: usize| match selection {
        TensorSelection::Full => true,
        TensorSelection::Range { axis, start, end } => {
            *axis + 1 < rank || (aligned(*start) && aligned(*end))
        }
        TensorSelection::Indices { axis, indices } => {
            *axis + 1 < rank
                || (aligned(indices.len())
                    && indices.chunks(block_bytes).all(|run| {
                        aligned(run[0])
                            && run
                                .iter()
                                .enumerate()
                                .all(|(offset, &index)| index == run[0] + offset)
                    }))
        }
        TensorSelection::Contiguous {
            offset_elements,
            shape,
        } => aligned(*offset_elements) && shape.last().is_some_and(|&last| aligned(last)),
    };
    let moves_whole_blocks = match recipe {
        DerivedWeightRecipe::Source {
            selection: chosen,
            key,
        } => {
            let rank = catalog
                .tensor_metadata(key)
                .map_err(Error::from)?
                .logical_shape
                .len();
            selection(chosen, rank)
        }
        DerivedWeightRecipe::Select {
            input,
            selection: chosen,
        } => selection(chosen, rank(input)?),
        DerivedWeightRecipe::Reshape { shape, .. } => {
            shape.last().is_some_and(|&last| last > 0 && aligned(last))
        }
        DerivedWeightRecipe::Transpose { axes, .. } => {
            axes.last().is_some_and(|&last| last + 1 == axes.len())
        }
        DerivedWeightRecipe::Concatenate { .. } => true,
        DerivedWeightRecipe::Stack { axis, inputs } => inputs
            .first()
            .map(rank)
            .transpose()?
            .is_some_and(|rank| *axis < rank),
        _ => false,
    };
    if !moves_whole_blocks {
        return Err(unsupported(
            "the ROCm backend rearranges GGUF blocks only by whole blocks",
        ));
    }
    recipe
        .operands()
        .into_iter()
        .try_for_each(|operand| whole_blocks(operand, catalog, block_bytes))
}

/// Whether a source of `encoding` is GGUF blocks.
fn is_gguf_blocks(encoding: &SourceTensorEncoding) -> bool {
    matches!(
        encoding,
        SourceTensorEncoding::Gguf { ggml_type, .. }
            if !matches!(ggml_type, GgmlType::F16 | GgmlType::Bf16 | GgmlType::F32 | GgmlType::I32)
    )
}

fn validate_source(encoding: SourceTensorEncoding) -> Result<(), Error> {
    match encoding {
        SourceTensorEncoding::Safetensors(dtype) | SourceTensorEncoding::RecipeOutput(dtype) => {
            native_dtype(&dtype.into()).map(|_| ())
        }
        SourceTensorEncoding::Gguf {
            ggml_type: GgmlType::F16 | GgmlType::Bf16 | GgmlType::F32 | GgmlType::I32,
            ..
        } => Ok(()),
        SourceTensorEncoding::Gguf { ggml_type, endian } if decodes(ggml_type, endian) => Ok(()),
        SourceTensorEncoding::Gguf { ggml_type, endian } => Err(refuse_blocks(
            ggml_type,
            endian,
            unsupported(format!(
                "the ROCm backend does not load {encoding:?} checkpoint sources"
            )),
        )),
        encoding => Err(unsupported(format!(
            "the ROCm backend does not load {encoding:?} checkpoint sources"
        ))),
    }
}

fn preflight_catalog(
    recipe: &DerivedWeightRecipe,
    catalog: &(impl RecipeCatalog + ?Sized),
    encoding: &impl Fn(&str) -> Result<SourceTensorEncoding, StoreError>,
) -> Result<Option<GgmlType>, Error> {
    let blocks = recipe_blocks(recipe, catalog, encoding)?;
    recipe_execution::preflight(
        recipe,
        catalog,
        &|node, output| {
            match node {
                DerivedWeightRecipe::Source { key, .. } => {
                    validate_source(encoding(key).map_err(Error::from)?)?;
                }
                DerivedWeightRecipe::DecodeBlocks { .. }
                | DerivedWeightRecipe::DecodeTensorFp8 { .. }
                | DerivedWeightRecipe::Reshape { .. }
                | DerivedWeightRecipe::Transpose { .. }
                | DerivedWeightRecipe::SubtractOne { .. }
                | DerivedWeightRecipe::Concatenate { .. }
                | DerivedWeightRecipe::Stack { .. }
                | DerivedWeightRecipe::Select { .. } => {}
                DerivedWeightRecipe::Cast { input, dtype }
                    if !matches!(
                        dtype,
                        RecipeDtype::F4 | RecipeDtype::F8E4M3 | RecipeDtype::F8E8M0
                    ) =>
                {
                    let input = input.infer(catalog).map_err(Error::invalid_input_source)?;
                    if matches!(
                        input.dtype(),
                        RecipeDtype::F4 | RecipeDtype::F8E4M3 | RecipeDtype::F8E8M0
                    ) {
                        return Err(unsupported("encoded FP8 values require an exact decoder"));
                    }
                }
                DerivedWeightRecipe::View {
                    input,
                    dtype: RecipeDtype::U8 | RecipeDtype::U32,
                    ..
                } => {
                    let input = input.infer(catalog).map_err(Error::invalid_input_source)?;
                    if !matches!(native_dtype(input.dtype())?, DType::U8 | DType::U32) {
                        return Err(unsupported(
                            "byte reinterpretation requires U8 or U32 storage",
                        ));
                    }
                }
                _ => {
                    return Err(unsupported(
                        "the ROCm backend does not execute this checkpoint recipe",
                    ))
                }
            }
            if output.dtype() == &RecipeDtype::F4
                && (!matches!(node, DerivedWeightRecipe::Source { .. })
                    || !output.shape().last().is_some_and(|width| width % 2 == 0))
            {
                return Err(unsupported(
                    "F4 requires a byte-aligned source followed by word lowering",
                ));
            }
            native_dtype(output.dtype())?;
            checked_shape(output.shape()).map(|_| ())
        },
        &Error::invalid_input_source,
        &|_, validate| validate(),
    )?;
    Ok(blocks)
}

/// Uploads one acquired GGUF selection: dense values, blocks as a packed
/// parameter, or with `encoded`, blocks as their plain encoded rows for a
/// recipe to rearrange.
fn materialize_gguf(
    lease: &oi_kit_inference_checkpoint::gguf_store::GgufLease,
    context: &RocmContext,
    encoded: bool,
) -> Result<RocmTensor, Error> {
    use oi_kit_inference_gguf::{ConvertedTensor, DenseDtype};
    if !lease.selection_is_materialized() {
        return Err(invalid(
            "GGUF read did not realize the selected tensor view",
        ));
    }
    let (_, _, converted) = lease
        .materialize_portable()
        .map_err(Error::from)?
        .into_parts();
    let admitted = lease.output_shape();
    let stored: RecipeDtype = lease.metadata().stored_dtype.clone().into();
    let shape_of = |shape: Vec<u64>| {
        shape
            .into_iter()
            .map(usize::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(Error::from)
    };
    match converted {
        ConvertedTensor::Dense(value) => {
            let dtype = match value.dtype {
                DenseDtype::F32 => RecipeDtype::F32,
                DenseDtype::F16 => RecipeDtype::F16,
                DenseDtype::Bf16 => RecipeDtype::BF16,
                DenseDtype::I32 => RecipeDtype::I32,
                other => {
                    return Err(unsupported(format!(
                        "the ROCm backend does not load dense GGUF {other:?}"
                    )))
                }
            };
            let shape = shape_of(value.shape)?;
            if shape != admitted || dtype != stored {
                return Err(invalid(
                    "GGUF parameter differs from its admitted shape or dtype",
                ));
            }
            upload(&value.data, &dtype, &shape, context)
        }
        ConvertedTensor::IQuant(value) => {
            let packed = shape_of(value.packed_shape().map_err(Error::other_source)?)?;
            if packed != admitted || stored != RecipeDtype::U8 {
                return Err(invalid(
                    "GGUF blocks differ from their admitted packed shape",
                ));
            }
            if encoded {
                return upload(&value.data, &RecipeDtype::U8, &packed, context);
            }
            load_blocks(&value, context)
        }
        _ => Err(unsupported(
            "the ROCm backend does not load converted affine or MXFP4 GGUF words",
        )),
    }
}

/// Uploads one acquired source selection, GGUF blocks as their packed rows.
fn import(lease: CheckpointLease, context: &RocmContext) -> Result<RocmTensor, Error> {
    context.check_healthy().map_err(Error::from)?;
    if let CheckpointLease::Gguf(lease) = lease {
        return materialize_gguf(&lease, context, false);
    }
    let bytes = lease
        .encoded_bytes()
        .ok_or_else(|| invalid("checkpoint lease did not expose an encoded byte span"))?;
    upload(
        bytes,
        &lease.metadata().stored_dtype.clone().into(),
        lease.output_shape(),
        context,
    )
}

fn reinterpret_bytes(
    input: &RocmTensor,
    dtype: &RecipeDtype,
    shape: &[usize],
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    let output = native_dtype(dtype)?;
    let shape = checked_shape(shape)?;
    let contiguous = input.compact(context)?;
    let flat = contiguous
        .array()
        .reshape(&[contiguous.array().element_count()])
        .and_then(|flat| flat.reinterpret(output))
        .map_err(native(context, "reinterpret checkpoint bytes"))?;
    RocmTensor::from_array(flat)?.reshape(&shape, context)
}

fn expand_e4m3(
    weight: &RocmTensor,
    scale: f32,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    let bytes = weight.read::<u8>(weight.array(), context)?;
    let values = oi_kit_inference_checkpoint::fp8::expand_e4m3(&bytes, scale);
    RocmTensor::from_f32_slice(&values, weight.shape(), context)
}

impl RecipeExecution for RocmContext {
    type Value = RocmTensor;
    type Retained = std::convert::Infallible;
    type Error = Error;

    fn import(
        &self,
        lease: CheckpointLease,
        _: &mut Vec<Self::Retained>,
    ) -> Result<RocmTensor, Error> {
        import(lease, self)
    }

    fn apply(
        &self,
        recipe: &DerivedWeightRecipe,
        operands: Vec<RocmTensor>,
        _: &mut Vec<Self::Retained>,
    ) -> Result<RocmTensor, Error> {
        let unary = || {
            let [input] = operands.as_slice() else {
                return Err(invalid("expected one recipe operand"));
            };
            Ok(input)
        };
        let axis =
            |axis: usize| i32::try_from(axis).map_err(|_| invalid("recipe axis exceeds i32"));
        match recipe {
            DerivedWeightRecipe::DecodeTensorFp8 { .. } => {
                let [weight, scale] = operands.as_slice() else {
                    return Err(invalid("invalid FP8 expansion operands"));
                };
                let values = scale.to_f32_vec(self)?;
                let [scale] = values.as_slice() else {
                    return Err(invalid("expected scalar FP8 weight scale"));
                };
                if !scale.is_finite() || *scale <= 0.0 {
                    return Err(invalid("expected positive finite FP8 weight scale"));
                }
                expand_e4m3(weight, *scale, self)
            }
            DerivedWeightRecipe::Reshape { shape, .. } => {
                unary()?.reshape(&checked_shape(shape)?, self)
            }
            DerivedWeightRecipe::Transpose { axes, .. } => {
                let axes = axes
                    .iter()
                    .map(|&a| axis(a))
                    .collect::<Result<Vec<_>, _>>()?;
                unary()?.transpose_axes(&axes, self)
            }
            DerivedWeightRecipe::Concatenate { axis: along, .. } => {
                RocmTensor::concatenate(&operands, axis(*along)?, self)
            }
            DerivedWeightRecipe::Stack { axis: along, .. } => {
                RocmTensor::stack(&operands, axis(*along)?, self)
            }
            DerivedWeightRecipe::Select { selection, .. } => {
                let input = unary()?;
                match selection {
                    TensorSelection::Full => Ok(input.clone()),
                    TensorSelection::Range {
                        axis: along,
                        start,
                        end,
                    } => {
                        let along = *along;
                        let mut index = vec![Index::Full; along + 1];
                        index[along] = Index::Range(
                            i32::try_from(*start).map_err(|_| invalid("selection exceeds i32"))?,
                            i32::try_from(*end).map_err(|_| invalid("selection exceeds i32"))?,
                        );
                        input.index(&index, self)
                    }
                    TensorSelection::Indices {
                        axis: along,
                        indices,
                    } => {
                        let indices = indices
                            .iter()
                            .map(|&index| i32::try_from(index))
                            .collect::<Result<Vec<_>, _>>()
                            .map_err(|_| invalid("selected index exceeds i32"))?;
                        let count = i32::try_from(indices.len())
                            .map_err(|_| invalid("selection exceeds i32"))?;
                        let indices = RocmTensor::from_i32_slice(&indices, &[count], self)?;
                        input.take_axis(&indices, axis(*along)?, self)
                    }
                    TensorSelection::Contiguous {
                        offset_elements,
                        shape,
                    } => {
                        let total = input.shape().iter().map(|&d| d as i64).product::<i64>();
                        let count = shape.iter().product::<usize>();
                        let start = i32::try_from(*offset_elements)
                            .map_err(|_| invalid("selection exceeds i32"))?;
                        let end = offset_elements
                            .checked_add(count)
                            .and_then(|end| i32::try_from(end).ok())
                            .ok_or_else(|| invalid("selection exceeds i32"))?;
                        let flat = input.reshape(
                            &[i32::try_from(total).map_err(|_| invalid("tensor exceeds i32"))?],
                            self,
                        )?;
                        flat.index(&[Index::Range(start, end)], self)?
                            .reshape(&checked_shape(shape)?, self)
                    }
                }
            }
            DerivedWeightRecipe::View { dtype, shape, .. } => {
                reinterpret_bytes(unary()?, dtype, shape, self)
            }
            DerivedWeightRecipe::Cast { dtype, .. } => {
                let input = unary()?;
                let target = native_dtype(dtype)?;
                input.cast_dtype(target, self)
            }
            DerivedWeightRecipe::SubtractOne { .. } => {
                let input = unary()?;
                wrap(
                    input
                        .array()
                        .binary_scalar(self.stream(), BinaryOp::Sub, Scalar::from(1.0f32)),
                    self,
                    "checkpoint subtract one",
                )
            }
            _ => Err(unsupported(
                "the ROCm backend does not execute this checkpoint recipe",
            )),
        }
    }

    fn store_error(&self, error: StoreError) -> Error {
        Error::from(error)
    }
}

/// Execution of a recipe over packed blocks (admitted by `recipe_blocks`):
/// sources are imported as their encoded rows, and the operations move
/// those bytes.
struct EncodedBlocks<'a>(&'a RocmContext);

impl RecipeExecution for EncodedBlocks<'_> {
    type Value = RocmTensor;
    type Retained = std::convert::Infallible;
    type Error = Error;

    fn import(
        &self,
        lease: CheckpointLease,
        _: &mut Vec<Self::Retained>,
    ) -> Result<RocmTensor, Error> {
        self.0.check_healthy().map_err(Error::from)?;
        let CheckpointLease::Gguf(lease) = lease else {
            return Err(invalid("a recipe over GGUF blocks read another source"));
        };
        materialize_gguf(&lease, self.0, true)
    }

    fn apply(
        &self,
        recipe: &DerivedWeightRecipe,
        operands: Vec<RocmTensor>,
        retained: &mut Vec<Self::Retained>,
    ) -> Result<RocmTensor, Error> {
        self.0.apply(recipe, operands, retained)
    }

    fn store_error(&self, error: StoreError) -> Error {
        Error::from(error)
    }
}

impl CheckpointParameterBackend for RocmNeuralBackend {
    type Parameter = RocmTensor;
    type MaterializedWeight = RocmTensor;
    type MaterializationContext = RocmContext;
    type Materialization = RocmTensor;
    type ParameterError = Error;

    fn preflight_recipe(
        recipe: &DerivedWeightRecipe,
        source: &dyn CheckpointSource,
    ) -> Result<(), Error> {
        preflight_catalog(recipe, source, &|key| {
            source
                .source_provenance(key)
                .map(|source| source.source_encoding)
        })
        .map(drop)
    }

    fn materialize(lease: CheckpointLease, context: &RocmContext) -> Result<RocmTensor, Error> {
        import(lease, context)
    }

    /// A recipe over packed blocks yields a new packed parameter owning
    /// exactly its encoded rows.
    fn materialize_recipe(
        recipe: &DerivedWeightRecipe,
        source: &dyn CheckpointSource,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        let blocks = preflight_catalog(recipe, source, &|key| {
            source
                .source_provenance(key)
                .map(|source| source.source_encoding)
        })?;
        match blocks {
            Some(format) if !matches!(recipe, DerivedWeightRecipe::Source { .. }) => {
                let rows = recipe_execution::execute(
                    recipe,
                    source,
                    &EncodedBlocks(context),
                    &mut Vec::new(),
                )?;
                Ok(rows.compact(context)?.with_blocks(format))
            }
            _ => recipe_execution::execute(recipe, source, context, &mut Vec::new()),
        }
    }

    fn materialized_weight(materialization: &RocmTensor) -> &RocmTensor {
        materialization
    }

    /// Returns the weight without waiting: its bytes were staged before
    /// `materialize` returned, and its upload is ordered on the
    /// materialization stream ahead of any later work there.
    fn finish_materialization(materialization: RocmTensor) -> Result<RocmTensor, Error> {
        Ok(materialization)
    }

    fn share_materialized_weight(weight: &RocmTensor) -> Result<RocmTensor, Error> {
        Ok(weight.clone())
    }

    /// A slot of GGUF blocks, which exists only for a format kept packed,
    /// takes the packed blocks of that format and its logical shape. A
    /// block-FP8 slot takes the E4M3 bytes of its shape, loaded as U8, and
    /// binding records its encoding on them. Any other slot takes a weight
    /// of its binding target.
    fn validate_bind(parameter: &RocmTensor, weight: &RocmTensor) -> Result<(), Error> {
        if let Some(Encoding::BlockFp8 { .. }) = parameter.encoding() {
            if parameter.shape() != weight.shape()
                || weight.dtype() != DType::U8
                || weight
                    .encoding()
                    .is_some_and(|other| Some(other) != parameter.encoding())
                || parameter.array().device().ordinal() != weight.array().device().ordinal()
            {
                return Err(invalid(
                    "materialized weight differs from its binding target",
                ));
            }
            return Ok(());
        }
        if parameter.encoding().is_some() {
            if parameter.shape() != weight.shape()
                || !weight.is_packed()
                || parameter.array().device().ordinal() != weight.array().device().ordinal()
                || parameter.encoding() != weight.encoding()
            {
                return Err(invalid(
                    "materialized weight differs from its binding target",
                ));
            }
            return Ok(());
        }
        let target = Self::parameter_target(parameter)
            .ok_or_else(|| invalid("unsupported destination parameter representation"))?;
        let dtype = recipe_dtype(weight.dtype())
            .ok_or_else(|| invalid("unsupported materialized parameter representation"))?;
        let shape = weight
            .shape()
            .iter()
            .map(|&dim| dim as usize)
            .collect::<Vec<_>>();
        if target.shape != shape
            || (target.dtype != dtype && !target.permitted_source_dtypes.contains(&dtype))
            || parameter.array().device().ordinal() != weight.array().device().ordinal()
            || parameter.encoding() != weight.encoding()
        {
            return Err(invalid(
                "materialized weight differs from its binding target",
            ));
        }
        Ok(())
    }

    fn bind(parameter: &mut RocmTensor, weight: RocmTensor) {
        *parameter = match parameter.encoding() {
            Some(encoding @ Encoding::BlockFp8 { .. }) => weight.with_encoding(encoding),
            _ => weight,
        };
    }
}

impl ExactParameterMaterializer<Self> for RocmNeuralBackend {
    /// A slot of GGUF blocks is bound to its encoded source rows (`[rows,
    /// row bytes]` of U8), which loading keeps packed.
    fn parameter_target(parameter: &RocmTensor) -> Option<ParameterBindingTarget> {
        if let Some(Encoding::BlockFp8 { .. }) = parameter.encoding() {
            return Some(ParameterBindingTarget {
                shape: parameter
                    .shape()
                    .iter()
                    .map(|&dim| usize::try_from(dim).ok())
                    .collect::<Option<_>>()?,
                dtype: RecipeDtype::U8,
                permitted_source_dtypes: vec![RecipeDtype::F8E4M3],
            });
        }
        if let Some(format) = parameter.blocks() {
            let &[rows, columns] = parameter.shape() else {
                return None;
            };
            let (block, bytes) = format.block_and_bytes().ok()?;
            let columns = usize::try_from(columns).ok()?;
            if block == 0 || !columns.is_multiple_of(block as usize) {
                return None;
            }
            return Some(ParameterBindingTarget {
                shape: vec![
                    usize::try_from(rows).ok()?,
                    columns / block as usize * bytes as usize,
                ],
                dtype: RecipeDtype::U8,
                permitted_source_dtypes: Vec::new(),
            });
        }
        let dtype = recipe_dtype(parameter.dtype())?;
        let permitted_source_dtypes = match dtype {
            RecipeDtype::F32 => vec![RecipeDtype::F16, RecipeDtype::BF16],
            RecipeDtype::U8 => vec![RecipeDtype::F8E8M0, RecipeDtype::F8E4M3],
            _ => Vec::new(),
        };
        Some(ParameterBindingTarget {
            shape: parameter.shape().iter().map(|&dim| dim as usize).collect(),
            dtype,
            permitted_source_dtypes,
        })
    }

    fn lower_mxfp4(
        _: DerivedWeightRecipe,
        _: &dyn CheckpointSource,
    ) -> Result<DerivedWeightRecipe, BackendFailure> {
        Err(BackendFailure::unsupported(
            "the ROCm backend does not execute MXFP4 projections",
        ))
    }

    fn quantizer(
        _: &RocmContext,
    ) -> Result<Box<dyn BoundedQuantizationBackend + '_>, BackendFailure> {
        Err(BackendFailure::unsupported(
            "checkpoint quantization is unavailable on ROCm",
        ))
    }
}

impl RocmNeuralBackend {
    /// Whether a checkpoint source of the descriptor's encoding is loaded
    /// into its executable format directly: dense SafeTensors, recipe and
    /// GGUF scalars into dense weights, little-endian GGUF blocks of a
    /// format with a device kernel into projections of the same block
    /// format, which keep them packed, and recipe outputs of packed rows
    /// into projections of such a format (materialization admits only
    /// recipes that move whole blocks). Blocks of the other formats are not
    /// supported directly (see `quantized`). SafeTensors E4M3 matrices go
    /// into block-FP8 projections of 128 x 128 blocks with floating-point
    /// scales, kept as their bytes (see `block_fp8`); other block-FP8
    /// geometries and exponent scales are not supported.
    pub fn supports_direct_lowering(descriptor: &WeightLoweringDescriptor) -> bool {
        let supported = match (descriptor.source(), descriptor.executable()) {
            (
                SourceTensorEncoding::Safetensors(dtype)
                | SourceTensorEncoding::RecipeOutput(dtype),
                LinearFormat::Dense,
            ) => matches!(
                dtype,
                StoredDtype::F32
                    | StoredDtype::F16
                    | StoredDtype::BF16
                    | StoredDtype::I32
                    | StoredDtype::I64
                    | StoredDtype::U8
                    | StoredDtype::F8E8M0
            ),
            (
                SourceTensorEncoding::Gguf {
                    ggml_type: GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 | GgmlType::I32,
                    ..
                },
                LinearFormat::Dense,
            ) => true,
            (
                SourceTensorEncoding::Gguf { ggml_type, endian },
                LinearFormat::GgufIQuant {
                    ggml_type: executable,
                    endian: executable_endian,
                },
            ) => {
                decodes(*ggml_type, *endian)
                    && *ggml_type == executable
                    && *endian == executable_endian
                    && *endian == Endian::Little
                    && descriptor.logical_shape().len() == 2
                    && descriptor.physical_shape() == descriptor.logical_shape()
            }
            (
                SourceTensorEncoding::Safetensors(StoredDtype::F8E4M3),
                LinearFormat::E4M3BlockFp8(format),
            ) => {
                crate::block_fp8::supported_format(format)
                    && descriptor.logical_shape().len() == 2
                    && descriptor.physical_shape() == descriptor.logical_shape()
            }
            (
                SourceTensorEncoding::RecipeOutput(StoredDtype::U8),
                LinearFormat::GgufIQuant {
                    ggml_type,
                    endian: Endian::Little,
                },
            ) => {
                crate::quantized::device_format(ggml_type).is_some()
                    && matches!(descriptor.logical_shape(), &[_, width]
                        if crate::quantized::packed_columns(
                            ggml_type,
                            descriptor.physical_shape().get(1).copied().unwrap_or(0),
                        ) == Some(width))
            }
            _ => false,
        };
        cfg!(target_endian = "little") && supported && descriptor.has_valid_direct_geometry()
    }
}

/// Failure while reading an admitted parameter onto a ROCm device.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RocmParameterReadError {
    /// Portable binding rejected the operation.
    #[error(transparent)]
    Binding(#[from] BackendFailure),
    /// The prepared source could not supply the selected bytes.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// Tensor materialization failed.
    #[error(transparent)]
    Tensor(#[from] Error),
    /// Portable residency rejected the copy.
    #[error(transparent)]
    Residency(#[from] oi_kit_inference_core::residency::ResidencyLedgerError),
    /// Conversion retention could not be observed or changed.
    #[error(transparent)]
    Retention(#[from] oi_kit_inference_core::residency::conversion_claim::ConversionRetentionError),
    /// A resource description is invalid.
    #[error(transparent)]
    Resources(#[from] oi_kit_inference_core::resources::ResourceDescriptionError),
    /// A realized residency copy differs from the extent admitted for it.
    #[error("residency unit {id}: {detail}")]
    ResidencyExtent {
        /// The unit whose copy was realized.
        id: oi_kit_inference_core::residency::OffloadUnitId,
        /// Which extent differs.
        detail: String,
    },
    /// A residency binding was looked up in a copy that does not hold it.
    #[error("residency unit {id} holds no {tier:?} binding {name:?}")]
    ResidencyBinding {
        /// The unit looked up.
        id: oi_kit_inference_core::residency::OffloadUnitId,
        /// The tier of the copy.
        tier: oi_kit_inference_core::residency::MemoryTier,
        /// The binding name.
        name: String,
    },
    /// A residency transfer failed on the device, so residency storage no
    /// longer accepts transfers.
    #[error("a ROCm residency transfer failed; residency storage is poisoned")]
    ResidencyPoisoned,
}

impl RocmParameterReadError {
    /// The neutral failure this error reports, keeping the kind of a
    /// failure the backend attached (out of memory stays
    /// `ResourceExhausted`).
    pub fn into_failure(self) -> BackendFailure {
        use oi_kit_inference_core::{residency::ResidencyLedgerError, BackendFailureKind};
        match self {
            Self::Binding(failure) => failure,
            Self::Tensor(error) => crate::into_failure(error),
            Self::Residency(error @ ResidencyLedgerError::BudgetExhausted { .. }) => {
                BackendFailure::new(BackendFailureKind::ResourceExhausted, error)
                    .with_model_state_preserved(true)
            }
            Self::ResidencyPoisoned => {
                BackendFailure::new(BackendFailureKind::InvalidSession, self)
            }
            error => BackendFailure::from_error(error),
        }
    }
}

impl From<RocmParameterReadError> for BackendFailure {
    fn from(error: RocmParameterReadError) -> Self {
        error.into_failure()
    }
}

impl oi_kit_inference_nn::ClassifiedError for RocmParameterReadError {
    /// The kind [`Self::into_failure`] reports.
    fn failure_kind(&self) -> oi_kit_inference_core::BackendFailureKind {
        use oi_kit_inference_core::{residency::ResidencyLedgerError, BackendFailureKind};
        match self {
            Self::Binding(failure) => failure.kind(),
            Self::Tensor(error) => {
                crate::backend_failure(error).map_or(error.kind(), BackendFailure::kind)
            }
            Self::Residency(ResidencyLedgerError::BudgetExhausted { .. }) => {
                BackendFailureKind::ResourceExhausted
            }
            Self::ResidencyPoisoned => BackendFailureKind::InvalidSession,
            _ => BackendFailureKind::Other,
        }
    }
}

impl ParameterReadScope for RocmContext {
    type DirectRead = oi_kit_inference_checkpoint::recipe::EncodedRecipeRead;
    type Value = RocmTensor;
    type Pending = Vec<RocmTensor>;
    type Error = RocmParameterReadError;

    fn slots(&self) -> std::num::NonZeroUsize {
        std::num::NonZeroUsize::MIN
    }

    /// Byte-preserving reads of dense sources. GGUF blocks take the
    /// ordinary path, which records their format.
    fn direct_read(
        &self,
        source: &dyn CheckpointSource,
        binding: &WeightBinding,
    ) -> Result<Option<Self::DirectRead>, RocmParameterReadError> {
        let direct;
        let recipe = match binding.recipe() {
            Some(recipe) => recipe,
            None => {
                direct = DerivedWeightRecipe::source(
                    binding.checkpoint_key(),
                    binding.selection().clone(),
                );
                &direct
            }
        };
        RocmNeuralBackend::preflight_recipe(recipe, source)?;
        for key in recipe.source_keys() {
            if is_gguf_blocks(&source.source_provenance(key)?.source_encoding) {
                return Ok(None);
            }
        }
        let read = recipe
            .prepare_encoded_read(source)
            .map_err(Error::invalid_input_source)?;
        if let Some(read) = &read {
            if read.output().byte_len != binding.expected_bytes() {
                return Err(invalid("direct read extent differs from its binding").into());
            }
        }
        Ok(read)
    }

    fn submit_direct(
        &mut self,
        reads: Vec<(Self::DirectRead, ParameterStorageLayout)>,
    ) -> Result<Self::Pending, RocmParameterReadError> {
        reads
            .into_iter()
            .map(|(read, _)| {
                let output = read.output().clone();
                let byte_len = usize::try_from(output.byte_len)
                    .map_err(|_| invalid("direct read exceeds the host address space"))?;
                let mut bytes = vec![0; byte_len];
                read.read_into(&mut bytes)?;
                upload(&bytes, &output.dtype, &output.shape, self).map_err(Into::into)
            })
            .collect()
    }

    fn submit_ordinary(
        &mut self,
        _: &str,
        input: ParameterReadInput<'_>,
    ) -> Result<Self::Pending, RocmParameterReadError> {
        let tensor = match input {
            ParameterReadInput::Lease(lease) => RocmNeuralBackend::materialize(lease, self),
            ParameterReadInput::Recipe(recipe, source) => {
                RocmNeuralBackend::materialize_recipe(recipe, source, self)
            }
        }?;
        Ok(vec![tensor])
    }

    fn take_values(
        &mut self,
        pending: Self::Pending,
    ) -> Result<Vec<RocmTensor>, RocmParameterReadError> {
        Ok(pending)
    }

    fn checkpoint_capacity_exhausted(error: &RocmParameterReadError) -> bool {
        let mut cause: Option<&dyn std::error::Error> = Some(error);
        while let Some(error) = cause {
            if matches!(
                error.downcast_ref::<StoreError>(),
                Some(StoreError::CapacityExhausted { .. })
            ) {
                return true;
            }
            cause = error.source();
        }
        false
    }
}
