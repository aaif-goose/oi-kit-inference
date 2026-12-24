//! Storage facts for the selected MLX projection path.
use oi_kit_inference_checkpoint::LinearFormat;
use oi_kit_inference_nn::{mechanism_memory::*, Error, TensorElementType};

use super::{allocation, bytes};
use crate::backend::nn::{native_quantization, nvfp4};

pub(super) fn record(
    result: &mut MechanismMemoryContract,
    invocation: &MechanismInvocation,
    device: Option<safemlx::DeviceType>,
    projection_pre_bias_element: Option<TensorElementType>,
) -> Result<(), Error> {
    let MechanismInvocation::Projection {
        rows,
        input,
        output,
        format,
        element,
        weight_element,
        bias,
        bias_element,
        arithmetic,
    } = *invocation
    else {
        unreachable!("dispatched projection invocation")
    };
    if arithmetic == oi_kit_inference_nn::LinearArithmetic::StaticE4M3 {
        result.storage.push(allocation(
            "static_e4m3_operands",
            bytes(&[rows, input], 4)?,
            MechanismStorageRole::Scratch,
            StorageRetention::Evaluation,
        ));
        if !device.is_some_and(native_quantization::uses_metal_device) {
            result.storage.push(allocation(
                "static_e4m3_expanded_weight",
                bytes(&[output, input], 4)?,
                MechanismStorageRole::ParameterConversion,
                StorageRetention::Evaluation,
            ));
            if input > 128 {
                // N products and N - 1 additions, excluding the final projection output.
                // The lazy evaluator can reuse partial buffers as dependencies retire.
                let mut partials = allocation(
                    "projection_partial_products",
                    bytes(&[rows, output, input.div_ceil(128) - 1, 2], 4)?,
                    MechanismStorageRole::Scratch,
                    StorageRetention::Evaluation,
                );
                partials.payload.lower = 0;
                partials.capacity = MechanismBytes::unknown(0);
                result.storage.push(partials);
            }
        }
    }
    if let oi_kit_inference_nn::LinearArithmetic::Compute(compute) = arithmetic {
        if compute != element {
            for (name, dimensions) in [
                ("projection_compute_input", vec![rows, input]),
                ("projection_compute_output", vec![rows, output]),
            ] {
                result.storage.push(allocation(
                    name,
                    bytes(&dimensions, element_bytes(compute))?,
                    MechanismStorageRole::Scratch,
                    StorageRetention::Evaluation,
                ));
            }
        }
    }
    #[cfg(target_vendor = "apple")]
    if arithmetic == oi_kit_inference_nn::LinearArithmetic::RowMajorAffine
        && device == Some(safemlx::DeviceType::Cpu)
        && format == LinearFormat::Dense
        && element == TensorElementType::F32
        && weight_element == Some(TensorElementType::Bf16)
        && !bias
        && rows == 1
        && input > 0
        && output > 0
    {
        use crate::backend::nn::matrix::{AFFINE_TILE_ELEMENTS, AFFINE_WORKERS};
        let height = (AFFINE_TILE_ELEMENTS as u64 / input).max(1).min(output);
        let workers = output.div_ceil(height).min(AFFINE_WORKERS as u64);
        let mut tiles = allocation(
            "aligned_affine_host_tiles",
            bytes(
                &[
                    workers,
                    (height * input)
                        .checked_add(15)
                        .ok_or_else(|| Error::backend("affine tile padding overflow"))?,
                ],
                4,
            )?,
            MechanismStorageRole::ParameterConversion,
            StorageRetention::Evaluation,
        );
        tiles.placement = MechanismPlacement::Host;
        tiles.payload.lower = 0;
        tiles.capacity = MechanismBytes::unknown(0);
        tiles.detail = "Conditional on contiguous BF16 rows. Each task reuses one aligned FP32 tile, including up to 15 padding elements.".into();
        result.storage.push(tiles);
    }
    if matches!(
        arithmetic,
        oi_kit_inference_nn::LinearArithmetic::ChannelMajorAffine
            | oi_kit_inference_nn::LinearArithmetic::RowMajorAffine
    ) {
        for (name, dimensions, scalar, role) in [
            (
                "channel_affine_input_layout",
                vec![rows, input],
                element_bytes(element),
                MechanismStorageRole::Scratch,
            ),
            (
                "channel_affine_weight_layout",
                vec![output, input],
                weight_element.map(element_bytes).unwrap_or(4),
                MechanismStorageRole::Scratch,
            ),
            (
                "channel_affine_host_output",
                vec![rows, output],
                element_bytes(element),
                MechanismStorageRole::Scratch,
            ),
            (
                "channel_affine_fp32_input",
                vec![rows, input],
                4,
                MechanismStorageRole::Scratch,
            ),
            (
                "channel_affine_fp32_weight",
                vec![output, input],
                4,
                MechanismStorageRole::ParameterConversion,
            ),
            (
                "channel_affine_fp32_output",
                vec![rows, output],
                4,
                MechanismStorageRole::Scratch,
            ),
        ] {
            let mut storage = allocation(
                name,
                bytes(&dimensions, scalar)?,
                role,
                StorageRetention::Unknown,
            );
            storage.payload.lower = 0;
            storage.capacity = MechanismBytes::unknown(0);
            storage.backing = MechanismBacking::Unknown;
            storage.detail = "conditional ordered-affine layout, CPU host output or FP32 fallback storage; exact branch needs bound dtype/layout and, for channel-major arithmetic, batch/time shape".into();
            if name == "channel_affine_host_output" {
                storage.placement = MechanismPlacement::Host;
            }
            result.storage.push(storage);
        }
        result.missing.push("ordered-affine layout sharing and retained fallback promotion need bound storage; channel-major singleton selection additionally needs batch/time shape, not flattened rows alone".into());
    }
    match format {
        LinearFormat::Dense => {
            if arithmetic.compute_element().unwrap_or(element) == TensorElementType::F32
                && matches!(
                    weight_element,
                    Some(TensorElementType::Bf16 | TensorElementType::F16)
                )
            {
                let mut promotion = allocation(
                    "promoted_weight",
                    bytes(&[input, output], 4)?,
                    MechanismStorageRole::ParameterConversion,
                    StorageRetention::Unknown,
                );
                promotion.backing = MechanismBacking::Unknown;
                promotion.detail = "ordinary F32 activation promotion; residency registry decides whether conversion is retained by a parameter owner or invocation-local".into();
                result.storage.push(promotion);
                result.missing.push("converted weight backing/retention requires the actual resident parameter owner".into());
            } else if weight_element.is_none() {
                result
                    .missing
                    .push("dense weight dtype and any promotion storage are unknown".into());
            }
        }
        LinearFormat::Affine(_)
        | LinearFormat::MxFp4
        | LinearFormat::MxFp8
        | LinearFormat::NvFp4Block => {
            result.missing.push("native packed matmul's internal activation conversions/workspace are opaque; packed parameters are borrowed".into());
            result.missing.push("packed matmul result promotion from scale and quantization-bias representations is not established; logical output representation remains conditional".into());
        }
        LinearFormat::NvFp4 => {
            let tile_rows = output.min(nvfp4::ROW_TILE as u64);
            let mut host = allocation(
                "nvfp4_host_tile",
                bytes(&[tile_rows, input], 6)?,
                MechanismStorageRole::Scratch,
                StorageRetention::NativeCompletion,
            );
            host.placement = MechanismPlacement::Host;
            let tile_element = arithmetic.compute_element().unwrap_or(element);
            let metal_decode_possible = cfg!(all(feature = "metal", not(feature = "cuda")))
                && device != Some(safemlx::DeviceType::Cpu)
                && matches!(
                    tile_element,
                    TensorElementType::F32 | TensorElementType::F16 | TensorElementType::Bf16
                );
            host.payload.lower = if metal_decode_possible {
                0
            } else {
                bytes(&[tile_rows, input], 4)?
            };
            host.capacity = MechanismBytes::unknown(host.payload.lower);
            host.detail = "Metal reads block scales for validation; checked host decoding can also require packed-row compaction and a bounded F32 tile".into();
            result.storage.push(host);
            let mut native = allocation(
                "nvfp4_native_tile",
                bytes(&[tile_rows, input], 4 + element_bytes(tile_element).max(4))?,
                MechanismStorageRole::ParameterConversion,
                StorageRetention::NativeCompletion,
            );
            native.payload.lower = bytes(&[tile_rows, input], element_bytes(tile_element))?;
            native.capacity = MechanismBytes::unknown(native.payload.lower);
            native.detail = "Metal decodes directly into the projection dtype when scale values permit; checked host decoding copies a bounded F32 tile to the device".into();
            result.storage.push(native);
        }
        LinearFormat::GgufIQuant { ggml_type, endian } => match device {
            Some(device) if native_quantization::uses_metal_device(device) => {
                use oi_kit_inference_gguf::GgmlType;
                if arithmetic == oi_kit_inference_nn::LinearArithmetic::GgmlBlockDot
                    && element == TensorElementType::F32
                    && !(ggml_type == GgmlType::Q5_0
                        && native_quantization::fused_q5_decode(rows, input))
                {
                    let (width, _) = ggml_type.block_and_bytes().map_err(Error::backend)?;
                    let blocks = input / width;
                    let code_bytes = if ggml_type == GgmlType::Q8_0
                        && native_quantization::dense_q8_matrix_tile(rows)
                    {
                        2
                    } else {
                        1
                    };
                    let mut codes = allocation(
                        "activation_codes",
                        bytes(&[rows, input], code_bytes)?,
                        MechanismStorageRole::Scratch,
                        StorageRetention::Evaluation,
                    );
                    if rows == 8 && code_bytes == 2 {
                        // A short causal append can request the scalar Q8 path.
                        codes.payload.lower = bytes(&[rows, input], 1)?;
                        codes.capacity.lower = codes.payload.lower;
                    }
                    result.storage.push(codes);
                    for (name, payload) in [
                        ("activation_scales", bytes(&[rows, blocks], 4)?),
                        (
                            "activation_block_sums",
                            bytes(&[rows, blocks, if width == 32 { 1 } else { 8 }], 4)?,
                        ),
                    ] {
                        result.storage.push(allocation(
                            name,
                            payload,
                            MechanismStorageRole::Scratch,
                            StorageRetention::Evaluation,
                        ));
                    }
                }
                result.missing.push("GGUF direct Metal kernel register/threadgroup scratch is native-private; no full dense weight conversion".into());
            }
            Some(device) => {
                let packed_dot = device == safemlx::DeviceType::Cpu
                    && arithmetic.compute_element().unwrap_or(element) == TensorElementType::F32
                    && endian == oi_kit_inference_gguf::Endian::Little
                    && crate::native_quantization::uses_packed_dot(ggml_type);
                let (name, payload) = if packed_dot {
                    let (values, size) =
                        oi_kit_inference_gguf::packed_dot::activation_block_geometry(ggml_type)
                            .expect("packed dot supports the selected encoding");
                    (
                        "packed_dot_activations",
                        bytes(&[rows, input.div_ceil(values as u64)], size as u64)?,
                    )
                } else {
                    (
                        "decoded_weight_block",
                        bytes(
                            &[ggml_type
                                .block_and_bytes()
                                .map_err(Error::invalid_input_source)?
                                .0],
                            4,
                        )?,
                    )
                };
                let mut workspace = allocation(
                    name,
                    payload,
                    MechanismStorageRole::Scratch,
                    StorageRetention::NativeCompletion,
                );
                workspace.placement = MechanismPlacement::Host;
                workspace.detail = "synchronous host contraction workspace".into();
                result.storage.push(workspace);
                let mut output = allocation(
                    "host_projection_output",
                    bytes(&[rows, output], 4)?,
                    MechanismStorageRole::Scratch,
                    StorageRetention::NativeCompletion,
                );
                output.placement = MechanismPlacement::Host;
                result.storage.push(output);
                if element != TensorElementType::F32 {
                    result.storage.push(allocation(
                        "float32_activation",
                        bytes(&[rows, input], 4)?,
                        MechanismStorageRole::Scratch,
                        StorageRetention::Evaluation,
                    ));
                }
            }
            None => result
                .missing
                .push("GGUF device selection is unknown (direct Metal or host contraction)".into()),
        },
        LinearFormat::E4M3BlockFp8(format) => {
            let fp32 = arithmetic.compute_element() == Some(TensorElementType::F32);
            let block_cols = format.block_columns as u64;
            let block_rows = format.block_rows as u64;
            let scale_rows = output.div_ceil(block_rows);
            let scale_cols = input.div_ceil(block_cols);
            let mut scratch = |name, size| {
                result.storage.push(allocation(
                    name,
                    size,
                    MechanismStorageRole::Scratch,
                    StorageRetention::Evaluation,
                ));
            };
            if !fp32 {
                scratch("fp8_activations", bytes(&[rows, input], 1)?);
                scratch("fp8_activation_scales", bytes(&[rows, scale_cols], 4)?);
            }
            if device == Some(safemlx::DeviceType::Cpu) {
                // dequantize_blocks decodes the E4M3 values before applying
                // the scales. Partial blocks require padded scale expansion.
                scratch("decoded_fp8_weight", bytes(&[output, input], 4)?);
                scratch("dequantized_weight", bytes(&[output, input], 4)?);
                if (output > block_rows && output % block_rows != 0)
                    || (input > block_cols && input % block_cols != 0)
                {
                    scratch(
                        "expanded_fp8_scales",
                        bytes(&[scale_rows, block_rows, scale_cols, block_cols], 4)?,
                    );
                }
                if !fp32 {
                    scratch("dequantized_activations", bytes(&[rows, input], 4)?);
                }
            } else if device.is_none() {
                result.missing.push(
                    "FP8 CPU fallback dequantized weight/input depends on selected device".into(),
                );
            }
        }
    }
    if bias {
        let scalar = projection_pre_bias_element.unwrap_or_else(|| {
            result
                .values
                .iter()
                .find(|value| value.name == "output")
                .expect("projection output")
                .element
        });
        result.storage.push(allocation(
            "pre_bias_output",
            bytes(&[rows, output], element_bytes(scalar))?,
            MechanismStorageRole::Scratch,
            StorageRetention::Evaluation,
        ));
        if format == LinearFormat::Dense && weight_element.is_none()
            || matches!(
                format,
                LinearFormat::Affine(_)
                    | LinearFormat::MxFp4
                    | LinearFormat::MxFp8
                    | LinearFormat::NvFp4Block
            )
            || matches!(format, LinearFormat::GgufIQuant { .. }) && device.is_none()
        {
            let pre_bias = result.storage.last_mut().expect("pre-bias output");
            pre_bias.payload = MechanismBytes::unknown(0);
            pre_bias.capacity = MechanismBytes::unknown(0);
        }
        if bias_element.is_none() {
            result.missing.push("ordinary bias dtype can further promote the final output; inspect its bound parameter metadata".into());
            if let Some(output) = result
                .storage
                .iter_mut()
                .find(|storage| storage.name == "output")
            {
                output.payload.upper = None;
            }
        }
    }
    Ok(())
}
