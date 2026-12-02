//! Pooling visibility masks, compared on the device from position ranges.

use oi_kit_inference_core::{cache::mechanisms::PoolingCacheStorage, BackendFailure};
use oi_kit_inference_nn::attention_mask::{LocalWindowVisibility, PooledWindowVisibility};
use saferocm::{Array, BinaryOp, DType, Scalar};

use super::{native, tensor, RocmCacheStorage};
use crate::{RocmContext, RocmTensor};

fn positions(
    range: std::ops::Range<i32>,
    shape: [usize; 2],
    context: &RocmContext,
) -> Result<Array, BackendFailure> {
    let length = usize::try_from(range.end - range.start).unwrap_or(0);
    Array::arange(
        context.stream(),
        DType::I32,
        i64::from(range.start),
        1,
        length,
    )
    .and_then(|positions| positions.reshape(&shape))
    .map_err(native(context, "pooling visibility"))
}

impl PoolingCacheStorage for RocmCacheStorage {
    fn local_visibility(
        geometry: LocalWindowVisibility,
        queue: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        let stream = queue.stream();
        let fail = native(queue, "local visibility");
        let [rows, columns] = geometry.shape().map(|n| n.max(0) as usize);
        let queries = positions(geometry.queries(), [rows, 1], queue)?;
        let keys = positions(geometry.keys(), [1, columns], queue)?;
        let causal = queries.binary(stream, BinaryOp::Ge, &keys).map_err(&fail)?;
        let recent = queries
            .binary_scalar(
                stream,
                BinaryOp::Sub,
                Scalar::I64(i64::from(geometry.max_past())),
            )
            .and_then(|earliest| keys.binary(stream, BinaryOp::Ge, &earliest))
            .map_err(&fail)?;
        tensor(
            causal
                .binary(stream, BinaryOp::And, &recent)
                .map_err(&fail)?,
        )
    }

    fn pooled_visibility(
        geometry: PooledWindowVisibility,
        queue: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        let stream = queue.stream();
        let fail = native(queue, "pooled visibility");
        let [rows, columns] = geometry.shape().map(|n| n.max(0) as usize);
        let pooled = positions(0..columns as i32, [1, columns], queue)?;
        // Query positions are non-negative, so integer division floors.
        let complete = positions(geometry.queries(), [rows, 1], queue)?
            .binary_scalar(stream, BinaryOp::Add, Scalar::I64(1))
            .and_then(|end| {
                end.binary_scalar(
                    stream,
                    BinaryOp::Div,
                    Scalar::I64(i64::from(geometry.ratio())),
                )
            })
            .map_err(&fail)?;
        tensor(
            pooled
                .binary(stream, BinaryOp::Lt, &complete)
                .map_err(&fail)?,
        )
    }
}
