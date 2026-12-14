//! E4M3 block-FP8 projections.
//!
//! A block-FP8 projection keeps its weight as the checkpoint's E4M3 bytes
//! (U8 `[rows, columns]`, tagged [`Encoding::BlockFp8`]) and its inverse
//! scales as their own parameter, one F32, F16 or BF16 value per 128 x 128
//! block, as stored. Only 128 x 128 blocks with floating-point scales are
//! supported.
//!
//! Explicit F32 compute preserves the widened input. Other policies apply
//! the shared `oi_kit_inference_nn::block_fp8::round_activation_rows`
//! arithmetic per 128 columns. The observer sees the same F32 operand as
//! the product. The decoded weight (`decode(byte) * scale`) is multiplied
//! and accumulated in F32, with bias added before the output cast.
//! The summation order is the matrix-vector kernel's for F32 operands for
//! every row count (`saferocm`'s `block_fp8_linear`), so a row's result does
//! not depend on how many rows share the projection: prompt rows equal the
//! same rows in one-token steps, under any prompt chunking. Dynamic
//! rounding flags non-finite blocks in the context's status word. The
//! owning submission reports invalid input at completion.

use oi_kit_inference_checkpoint::{BlockFp8Format, BlockFp8ScaleEncoding, LinearFormat};
use oi_kit_inference_nn::{
    Error, LinearArithmetic, LinearFormatSpec, Parameter, ProjectionInputObserver, Tensor,
    TensorElementType,
};
use saferocm::{
    array::{BlockFp8Matrix, BLOCK_FP8_EDGE},
    DType,
};

use crate::{
    error::{invalid, unsupported},
    tensor::{wrap, Encoding},
    RocmContext, RocmTensor,
};

/// Whether this backend loads block-FP8 weights of `format`: 128 x 128
/// blocks with floating-point inverse scales.
pub(crate) fn supported_format(format: BlockFp8Format) -> bool {
    format.block_rows as usize == BLOCK_FP8_EDGE
        && format.block_columns as usize == BLOCK_FP8_EDGE
        && format.scale_encoding == BlockFp8ScaleEncoding::FloatingPoint
}

/// The encoding of a `[rows, columns]` projection weight declared by
/// `spec`, which must be block-FP8; a typed rejection for formats this
/// backend does not load.
pub(crate) fn encoding(spec: &LinearFormatSpec, rows: i32) -> Result<Encoding, Error> {
    spec.validate()?;
    let LinearFormat::E4M3BlockFp8(format) = spec.encoding() else {
        return Err(invalid("expected a block-FP8 projection"));
    };
    if !supported_format(format) {
        return Err(unsupported(format!(
            "the ROCm backend loads block-FP8 weights only in 128 x 128 blocks with \
             floating-point scales, not {format:?}"
        )));
    }
    let rows = usize::try_from(rows).map_err(|_| invalid("negative projection rows"))?;
    Ok(Encoding::BlockFp8 {
        rows_per_partition: spec.row_layout().rows_per_partition(rows)?,
    })
}

/// The slot of the scale companion of a `[rows, columns]` block-FP8 weight.
pub(crate) fn scale_slot(
    spec: &LinearFormatSpec,
    rows: i32,
    columns: i32,
    context: &RocmContext,
) -> Result<Parameter<RocmTensor>, Error> {
    let parameter = spec
        .scale()
        .ok_or_else(|| invalid("block-FP8 projection without a scale companion"))?;
    let extent = |value: i32| usize::try_from(value).map_err(|_| invalid("negative extent"));
    let shape = [
        spec.row_layout()
            .scale_rows(extent(rows)?, BLOCK_FP8_EDGE)?,
        extent(columns)?.div_ceil(BLOCK_FP8_EDGE),
    ];
    let shape = shape
        .iter()
        .map(|&dim| i32::try_from(dim).map_err(|_| invalid("scale extent exceeds i32")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Parameter::new(
        parameter.clone(),
        RocmTensor::placeholder(&shape, context)?,
    ))
}

/// `input @ Wᵀ + bias` for a block-FP8 `weight` with `scales` (see the
/// module documentation). The caller applies the requested input cast.
pub(crate) fn project(
    input: &RocmTensor,
    arithmetic: LinearArithmetic,
    weight: &RocmTensor,
    scales: &RocmTensor,
    bias: Option<&RocmTensor>,
    observer: Option<&mut dyn ProjectionInputObserver<RocmTensor>>,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    let Some(Encoding::BlockFp8 { rows_per_partition }) =
        weight.encoding().filter(|_| weight.is_packed())
    else {
        return Err(invalid("block-FP8 projection weight is not loaded"));
    };
    let dtype = input.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Err(unsupported(format!(
            "block-FP8 projections take F32, F16 or BF16 inputs, not {dtype}"
        )));
    }
    let stream = context.stream();
    let rounded;
    let activation = if arithmetic.compute_element() == Some(TensorElementType::F32) {
        input
    } else {
        let result = {
            let mut validation = context.validation();
            input.array().round_block_fp8_rows(
                stream,
                BLOCK_FP8_EDGE,
                validation.status_for_update(),
            )
        };
        rounded = wrap(result, context, "round block-FP8 activations")?;
        &rounded
    };
    if let Some(observer) = observer {
        observer.observe(activation)?;
    }
    let bias = bias
        .map(|bias| bias.cast_float(TensorElementType::F32, context))
        .transpose()?;
    let matrix = BlockFp8Matrix {
        weight: weight.array(),
        scales: scales.array(),
        rows_per_partition,
    };
    wrap(
        activation.array().block_fp8_linear(
            stream,
            &matrix,
            bias.as_ref().map(RocmTensor::array),
            dtype,
        ),
        context,
        "block-FP8 projection",
    )
}
