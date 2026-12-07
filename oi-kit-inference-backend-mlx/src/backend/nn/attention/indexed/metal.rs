//! Resident selected-row attention with one bounded workgroup per query head.
use crate::{
    backend::nn::{ordered_f32::attention_row_header, tensor::register_device_validation},
    MlxTensor,
};
use oi_kit_inference_nn::{AttentionArithmetic, IndexedAttentionInput};
use safemlx::{
    error::Exception,
    fast::{CustomKernelConfig, MetalKernel},
    Array, Dtype, Stream,
};
use std::cell::RefCell;

pub(super) fn prefill(
    input: &IndexedAttentionInput<'_, MlxTensor>,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    let query = input.queries.as_array();
    let keys = input.keys.as_array();
    let values = input.values.as_array();
    let positions = input.selected_positions.as_array();
    let slots = positions.dim(2);
    if !(1..=super::MAX_METAL_PREFILL_SLOTS).contains(&(slots as u64))
        || input.local.is_some()
        || input.sinks.is_some()
        || input.mask.is_some()
        || input.validity.is_some()
        || input.arithmetic == AttentionArithmetic::Fused
        || positions.dtype() != Dtype::Int32
        || [query, keys, values]
            .iter()
            .any(|a| a.dtype() != Dtype::Float32)
    {
        return Ok(None);
    }
    let [batch, heads, rows, _] = *query.shape() else {
        unreachable!("validated indexed queries have four axes")
    };
    let banks = batch
        .checked_mul(heads)
        .ok_or_else(|| Exception::custom("indexed attention head count overflows"))?;
    const THREADS: i32 = 128;
    let config = CustomKernelConfig::new()
        .with_template_arg_int("THREADS", THREADS)
        .with_template_arg_int("CAPACITY", (slots as u32).max(4).next_power_of_two() as i32)
        .with_grid([THREADS, rows, banks])
        .with_thread_group([THREADS, 1, 1])
        .with_output_arg([batch, heads, rows, values.dim(3)], Dtype::Float32)
        .with_output_arg([batch, rows], Dtype::Bool);
    let offset = Array::from_int(input.key_position_offset);
    let scale = Array::from_f32(input.scale);
    thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    KERNEL.with_borrow_mut(|kernel| {
        if kernel.is_none() {
            *kernel = Some(MetalKernel::new(
                "indexed_f32_prefill",
                ["query", "keys", "values", "positions", "offset", "scale"],
                ["out", "invalid"],
                include_str!("prefill.metal"),
                attention_row_header(),
                false,
                false,
            )?);
        }
        let outputs = kernel
            .as_ref()
            .expect("initialized indexed attention kernel")
            .apply_device(
                [query, keys, values, positions, &offset, &scale],
                &config,
                stream,
            )?;
        let [output, invalid] = outputs
            .try_into()
            .map_err(|_| Exception::custom("expected indexed attention and position validation"))?;
        register_device_validation(
            invalid.any(false, stream)?,
            "indexed position is outside retained source",
        )?;
        Ok(Some(output))
    })
}
