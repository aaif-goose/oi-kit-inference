//! Native frequency-based rotary encoding with explicit table and product precision.
use oi_kit_inference_nn::RotaryArithmetic;
use safemlx::{error::Exception, Array, Stream};

#[allow(clippy::too_many_arguments)]
pub(super) fn forward(
    input: &Array,
    frequencies: &Array,
    dimensions: i32,
    traditional: bool,
    offset: i32,
    amplitude: f32,
    arithmetic: RotaryArithmetic,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        use safemlx::{
            fast::{CustomKernelConfig, MetalKernel},
            DeviceType, Dtype,
        };
        use std::cell::RefCell;
        thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
        if input.size() == 0
            || input.shape().len() < 2
            || dimensions <= 0
            || dimensions % 2 != 0
            || dimensions > input.dim(-1)
            || frequencies.dtype() != Dtype::Float32
            || frequencies.shape() != [dimensions / 2]
        {
            return Ok(None);
        }
        let length = input.dim(-2);
        let input_table = match (arithmetic, input.dtype()) {
            (
                RotaryArithmetic::InputProducts | RotaryArithmetic::VectorInputProducts,
                Dtype::Float32,
            ) => false,
            (RotaryArithmetic::InputProducts, Dtype::Bfloat16)
            | (
                RotaryArithmetic::InputTableFloat32Products,
                Dtype::Bfloat16 | Dtype::Float16 | Dtype::Float32,
            ) => {
                // MLX derives its table step from the first two rounded positions.
                // Beyond consecutive FP32 integers it can repeat or skip positions.
                let unit_step = (-(1 << 24)..(1 << 24)).contains(&offset);
                if offset.checked_add(length).is_none() || (length > 1 && !unit_step) {
                    return Ok(None);
                }
                true
            }
            _ => return Ok(None),
        };
        if stream.get_device()?.get_type()? != DeviceType::Gpu {
            return Ok(None);
        }
        let width = input.dim(-1);
        let planes = i32::try_from(input.size() / width as usize / length as usize)
            .map_err(|_| Exception::custom("rotary plane count overflow"))?;
        let work = width - dimensions / 2;
        // arange<F32> rounds the start before adding each sequence index.
        let position = Array::from_f32(offset as f32);
        let scale = Array::from_f32(amplitude);
        let columns = work.min(128);
        let config = CustomKernelConfig::new()
            .with_template_arg_int("WIDTH", width)
            .with_template_arg_int("DIMENSIONS", dimensions)
            .with_template_arg_bool("TRADITIONAL", traditional)
            .with_template_arg_bool("INPUT_TABLE", input_table)
            .with_template_arg_bool(
                "ROUND_PRODUCTS",
                input_table && arithmetic == RotaryArithmetic::InputProducts,
            )
            .with_template_arg_bool(
                "VECTOR_TABLE",
                arithmetic == RotaryArithmetic::VectorInputProducts,
            )
            .with_template_arg_dtype("T", input.dtype())
            .with_grid([work, length, planes])
            .with_thread_group([columns, length.min(128 / columns), 1])
            .with_output_arg(input.shape(), input.dtype());
        KERNEL.with_borrow_mut(|kernel| {
            if kernel.is_none() {
                *kernel = Some(MetalKernel::new(
                    "ordered_frequency_rotary",
                    ["input", "frequencies", "position", "amplitude"],
                    ["output"],
                    include_str!("input_products.metal"),
                    oi_kit_inference_nn::arithmetic::ordered_metal::PAIRED_F32,
                    false,
                    false,
                )?);
            }
            kernel
                .as_ref()
                .expect("rotary kernel initialized")
                .apply_one_device([input, frequencies, &position, &scale], &config, stream)
                .map(Some)
        })
    }
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    {
        let _ = (
            input,
            frequencies,
            dimensions,
            traditional,
            offset,
            amplitude,
            arithmetic,
            stream,
        );
        Ok(None)
    }
}
