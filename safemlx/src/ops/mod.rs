//! Operations

mod arithmetic;
mod conversion;
mod convolution;
mod cpu_rows;
mod cumulative;
mod factory;
#[cfg(target_vendor = "apple")]
mod host_projection;
mod io;
mod logical;
mod other;
mod quantization;
mod reduction;
mod shapes;
mod sort;

pub mod indexing;

pub use arithmetic::*;
pub use conversion::*;
pub use convolution::*;
pub use cpu_rows::*;
pub use cumulative::*;
pub use factory::*;
#[cfg(target_vendor = "apple")]
pub use host_projection::*;
pub use logical::*;
pub use other::*;
pub use quantization::*;
pub use reduction::*;
pub use shapes::*;
pub use sort::*;

fn optional_dtype_none() -> safemlx_sys::mlx_optional_dtype {
    safemlx_sys::mlx_optional_dtype {
        value: safemlx_sys::mlx_dtype__MLX_FLOAT32, // default value, ignored when has_value is false
        has_value: false,
    }
}
