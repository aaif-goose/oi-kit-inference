//! Metal projection and gather over self-contained four-bit weight groups.
use safemlx::{
    error::Exception,
    fast::{CustomKernelConfig, MetalKernel},
    Array, Dtype, Stream,
};
use std::cell::RefCell;

pub(crate) fn apply(
    operand: &Array,
    weight: &Array,
    lookup: bool,
    stream: &Stream,
) -> Result<Array, Exception> {
    use oi_kit_inference_checkpoint::recipe::BlockEncoding;
    let invalid = || Exception::custom("invalid packed Metal projection geometry");
    let dimensions = weight
        .shape()
        .iter()
        .map(|&n| n as usize)
        .collect::<Vec<_>>();
    let [_, width] = BlockEncoding::projection_shape(&dimensions).ok_or_else(invalid)?;
    let width = i32::try_from(width).map_err(|_| invalid())?;
    let rows = weight.dim(0);
    let mut shape = operand.shape().to_vec();
    let (columns, tokens) = if lookup {
        shape.push(width);
        (width, operand.size())
    } else {
        if shape.pop() != Some(width) || operand.dtype() != Dtype::Float32 {
            return Err(invalid());
        }
        shape.push(rows);
        (rows, operand.size() / width as usize)
    };
    if tokens == 0 || weight.dtype() != Dtype::Uint8 {
        return Err(invalid());
    }
    let operand = if lookup {
        operand.reshape(&[-1], stream)?
    } else {
        operand.reshape(&[-1, width], stream)?
    };
    let tiles = if lookup { tokens } else { tokens.div_ceil(4) };
    let config = CustomKernelConfig::new()
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_int("ROWS", rows)
        .with_template_arg_int("PACKET", weight.dim(2))
        .with_template_arg_bool("LOOKUP", lookup)
        .with_grid([columns, i32::try_from(tiles).map_err(|_| invalid())?, 1])
        .with_thread_group([columns.min(128), 1, 1])
        .with_output_arg(shape, Dtype::Float32);
    thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    KERNEL.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "packed_block_rows",
                ["operand", "codes"],
                ["out"],
                include_str!("block_rows.metal"),
                "",
                true,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("initialized packed kernel")
            .apply_one_device([&operand, weight], &config, stream)
    })
}
