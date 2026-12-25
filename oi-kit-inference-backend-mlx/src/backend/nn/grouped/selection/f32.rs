//! Binary32 routing stages execute on the selector's stream.
use super::*;
use oi_kit_inference_nn::routing_selection::{F32_ROUTING_SOURCE, PARTITION_SOURCE};
use safemlx::fast::CustomKernelConfig;
use std::cell::RefCell;

#[cfg(feature = "cuda")]
use safemlx::fast::CudaKernel as Kernel;
#[cfg(not(feature = "cuda"))]
use safemlx::fast::MetalKernel as Kernel;

fn apply(
    cached: &'static std::thread::LocalKey<RefCell<Option<Kernel>>>,
    name: &str,
    body: &str,
    inputs: &[(&str, &Array)],
    config: &CustomKernelConfig,
    stream: &Stream,
) -> Result<Array, Exception> {
    cached.with_borrow_mut(|kernel| {
        if kernel.is_none() {
            #[cfg(feature = "cuda")]
            let (prefix, init) = ("uint row = blockIdx.x * blockDim.x + threadIdx.x;\n", 0);
            #[cfg(not(feature = "cuda"))]
            let (prefix, init) = ("uint row = thread_position_in_grid.x;\n", false);
            let header = [
                oi_kit_inference_nn::arithmetic::STABLE_EXP_SOURCE,
                PARTITION_SOURCE,
                F32_ROUTING_SOURCE,
            ]
            .join("\n");
            *kernel = Some(Kernel::new(
                name,
                inputs.iter().map(|(name, _)| *name),
                ["out"],
                [prefix, "if (row >= ROWS) return;\n", body].concat(),
                header,
                true,
                init,
            )?);
        }
        kernel
            .as_ref()
            .expect("initialized routing kernel")
            .apply_device(inputs.iter().map(|(_, array)| *array), config, stream)?
            .pop()
            .ok_or_else(|| Exception::custom("missing routing kernel output"))
    })
}

fn config(rows: i32, width: i32) -> CustomKernelConfig {
    CustomKernelConfig::new()
        .with_template_arg_int("ROWS", rows)
        .with_template_arg_int("WIDTH", width)
        .with_grid([rows, 1, 1])
        .with_thread_group([32, 1, 1])
}

pub(super) fn softmax(logits: &Array, stream: &Stream) -> Result<Array, Exception> {
    thread_local! { static KERNEL: RefCell<Option<Kernel>> = const { RefCell::new(None) }; }
    let rows = logits.dim(0);
    if rows == 0 {
        return Ok(logits.clone());
    }
    let config = config(rows, logits.dim(1)).with_output_arg(logits.shape(), Dtype::Float32);
    apply(
        &KERNEL,
        "routing_softmax_f32",
        "size_t base = size_t(row) * WIDTH; route_softmax(x + base, out + base, WIDTH);",
        &[("x", logits)],
        &config,
        stream,
    )
}

pub(super) fn binary(
    lhs: &Array,
    rhs: &Array,
    product: bool,
    stream: &Stream,
) -> Result<Array, Exception> {
    thread_local! { static KERNEL: RefCell<Option<Kernel>> = const { RefCell::new(None) }; }
    let rhs = safemlx::ops::broadcast_to(rhs, lhs.shape(), stream)?;
    if lhs.size() == 0 {
        return Ok(lhs.clone());
    }
    let elements = i32::try_from(lhs.size())
        .map_err(|_| Exception::custom("routing tensor exceeds device indexing"))?;
    let config = config(elements, 1)
        .with_template_arg_bool("PRODUCT", product)
        .with_output_arg(lhs.shape(), Dtype::Float32);
    apply(&KERNEL, "routing_binary_f32",
          "out[row] = PRODUCT ? route_product(x[row], float(y[row]), false) : route_add(x[row], float(y[row]));",
          &[("x",lhs),("y",&rhs)],&config,stream)
}

pub(super) fn to_bfloat16(values: &Array, stream: &Stream) -> Result<Array, Exception> {
    if values.size() == 0 {
        return values.as_dtype(Dtype::Bfloat16, stream);
    }
    thread_local! { static KERNEL: RefCell<Option<Kernel>> = const { RefCell::new(None) }; }
    let elements = i32::try_from(values.size())
        .map_err(|_| Exception::custom("routing tensor exceeds device indexing"))?;
    let config = config(elements, 1).with_output_arg(values.shape(), Dtype::Uint16);
    apply(
        &KERNEL,
        "routing_bfloat16",
        "out[row] = route_bf16(x[row]);",
        &[("x", values)],
        &config,
        stream,
    )?
    .view_dtype(Dtype::Bfloat16, stream)
}

pub(super) fn rank(
    selector: &TopKGroupSelector,
    scores: &Array,
    stream: &Stream,
) -> Result<Array, Exception> {
    thread_local! { static KERNEL: RefCell<Option<Kernel>> = const { RefCell::new(None) }; }
    let rows = scores.dim(0);
    if rows == 0 {
        return zeros_dtype(&[0, selector.top_k], Dtype::Uint32, stream);
    }
    let width = selector.group_count;
    let extra = if selector.n_group == selector.topk_group {
        0
    } else {
        selector
            .n_group
            .checked_mul(2)
            .ok_or_else(|| Exception::custom("group count overflow"))?
    };
    let scratch = width
        .checked_add(extra)
        .ok_or_else(|| Exception::custom("routing rank width overflow"))?;
    let local = scratch <= 1024;
    let stride = if local { selector.top_k } else { scratch };
    let config = config(rows, width)
        .with_template_arg_int("COUNT", selector.top_k)
        .with_template_arg_int("GROUPS", selector.n_group)
        .with_template_arg_int("SELECTED", selector.topk_group)
        .with_template_arg_bool("RANKED", selector.order == GroupSelectionOrder::Ranked)
        .with_template_arg_bool("LOCAL", local)
        .with_template_arg_int("SCRATCH", scratch)
        .with_template_arg_int("STRIDE", stride)
        .with_output_arg([rows, stride], Dtype::Uint32);
    let ids = apply(
        &KERNEL,
        "routing_rank_f32",
        r#"
        auto values = x + size_t(row) * WIDTH;
        auto dest = out + size_t(row) * STRIDE;
        if constexpr (LOCAL) {
            uint ids[SCRATCH];
            route_rank(values, ids, WIDTH, COUNT, GROUPS, SELECTED, RANKED);
            for (int i = 0; i < COUNT; ++i) dest[i] = ids[i];
        } else {
            route_rank(values, dest, WIDTH, COUNT, GROUPS, SELECTED, RANKED);
        }"#,
        &[("x", scores)],
        &config,
        stream,
    )?;
    if local {
        Ok(ids)
    } else {
        ids.try_index_device((.., ..selector.top_k), stream)
    }
}

pub(super) fn weights(
    selector: &TopKGroupSelector,
    scores: &Array,
    stream: &Stream,
) -> Result<Array, Exception> {
    if scores.size() == 0 || (!selector.norm_topk_prob && selector.coefficient_scale == 1.0) {
        return Ok(scores.clone());
    }
    thread_local! { static KERNEL: RefCell<Option<Kernel>> = const { RefCell::new(None) }; }
    let config = config(scores.dim(0), scores.dim(1))
        .with_template_arg_bool("NORM", selector.norm_topk_prob)
        .with_template_arg_bool(
            "PARTITION",
            selector.order == GroupSelectionOrder::Partition,
        )
        .with_output_arg(scores.shape(), Dtype::Float32);
    let params = Array::from_slice(
        &[selector.normalization_epsilon, selector.coefficient_scale],
        &[2],
    );
    apply(
        &KERNEL,
        "routing_weights_f32",
        r#"
        size_t base = size_t(row) * WIDTH;
        route_weights(x + base, out + base, WIDTH, NORM, params[0], params[1], PARTITION);"#,
        &[("x", scores), ("params", &params)],
        &config,
        stream,
    )
}

pub(super) fn select(
    selector: &TopKGroupSelector,
    logits: &Array,
    input: Dtype,
    stream: &Stream,
) -> Result<Option<GroupSelectionOutput>, Exception> {
    let width = selector.group_count;
    if selector.score_function != TopKGroupScoring::Softmax
        || routing_dtype(selector.arithmetic.scores, input, logits.dtype()) != Dtype::Float32
        || selector.n_group != 1
        || selector.e_score_correction_bias.as_ref().is_some()
        || selector.learned_coefficient_scale.as_ref().is_some()
        || (cfg!(feature = "cuda") && logits.dim(0) > u16::MAX as i32)
        || width > 1024
        || selector.top_k > 32
        || logits.size() == 0
        || stream.get_device()?.get_type()? != safemlx::DeviceType::Gpu
    {
        return Ok(None);
    }
    let rows = logits.dim(0);
    let shape = [rows, selector.top_k];
    let dtype = routing_dtype(selector.arithmetic.coefficients, input, Dtype::Float32);
    let bfloat = dtype == Dtype::Bfloat16;
    let cfg = CustomKernelConfig::new()
        .with_template_arg_bool("BF16_WEIGHTS", bfloat)
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_int("COUNT", selector.top_k)
        .with_template_arg_bool("RANKED", selector.order == GroupSelectionOrder::Ranked)
        .with_template_arg_bool("NORM", selector.norm_topk_prob)
        .with_template_arg_int("EPS", selector.normalization_epsilon.to_bits() as i32)
        .with_template_arg_int("SCALE", selector.coefficient_scale.to_bits() as i32)
        .with_thread_group([32, 1, 1])
        .with_grid([32, rows, 1])
        .with_output_arg(shape, Dtype::Uint32)
        .with_output_arg(shape, Dtype::Float32)
        .with_output_arg(
            shape,
            if bfloat {
                Dtype::Uint16
            } else {
                Dtype::Float32
            },
        );
    thread_local! { static FUSED: RefCell<Option<Kernel>> = const { RefCell::new(None) }; }
    FUSED.with_borrow_mut(|kernel| {
        if kernel.is_none() {
            #[cfg(feature = "cuda")]
            let init = 0;
            #[cfg(not(feature = "cuda"))]
            let init = false;
            *kernel = Some(Kernel::new(
                "softmax_topk_f32",
                ["x"],
                ["indices", "selected", "weights"],
                include_str!("softmax_topk.h"),
                [
                    oi_kit_inference_nn::arithmetic::STABLE_EXP_SOURCE,
                    PARTITION_SOURCE,
                    F32_ROUTING_SOURCE,
                    "\n#ifndef __CUDACC__\n",
                    include_str!("cooperative.metal"),
                    "\n#endif\n",
                ]
                .join("\n"),
                true,
                init,
            )?);
        }
        let [indices, scores, weights]: [Array; 3] = kernel
            .as_ref()
            .expect("initialized routing kernel")
            .apply_device([logits], &cfg, stream)?
            .try_into()
            .map_err(|_| Exception::custom("expected three routing outputs"))?;

        Ok(Some(GroupSelectionOutput {
            indices,
            scores,
            weights: if bfloat {
                weights.view_dtype(dtype, stream)?
            } else {
                weights.as_dtype(dtype, stream)?
            },
        }))
    })
}
