//! CPU row kernels scheduled as ordinary MLX graph operations.
use crate::{array::ArrayElement, error::Result, utils::guard::Guarded, Array, Stream};
use std::{
    ffi::{c_char, c_void},
    panic::{catch_unwind, AssertUnwindSafe},
    ptr, slice,
};

/// Maps each row of a two-dimensional F32 array on the selected CPU stream.
/// Both widths must be positive. Empty batches produce an empty matrix.
/// The kernel receives a contiguous input row and a zeroed, disjoint output
/// row. Errors surface at evaluation or stream synchronization. The kernel
/// executes on an MLX worker and must operate on its slices without reentering MLX.
pub fn map_cpu_rows<T, F>(
    input: &Array,
    output_width: i32,
    stream: &Stream,
    kernel: F,
) -> Result<Array>
where
    T: ArrayElement,
    F: Fn(&[f32], &mut [T]) -> std::result::Result<(), &'static str> + Send + Sync + Copy + 'static,
{
    unsafe extern "C" fn apply<T, F>(
        context: *const c_void,
        input: *const f32,
        width: usize,
        output: *mut c_void,
        columns: usize,
        error_len: *mut usize,
    ) -> *const c_char
    where
        T: ArrayElement,
        F: Fn(&[f32], &mut [T]) -> std::result::Result<(), &'static str>,
    {
        // The primitive retains the boxed kernel through dispatch. Each call
        // covers one initialized CPU row of the sealed element type selected
        // below, with fresh output storage disjoint from every input.
        let result = catch_unwind(AssertUnwindSafe(|| unsafe {
            (&*context.cast::<F>())(
                slice::from_raw_parts(input, width),
                slice::from_raw_parts_mut(output.cast::<T>(), columns),
            )
        }));
        let message = match result {
            Ok(Ok(())) => return ptr::null(),
            Ok(Err(message)) => message,
            Err(_) => "CPU row kernel panicked",
        };
        unsafe {
            *error_len = message.len();
        }
        message.as_ptr().cast()
    }

    unsafe extern "C" fn release<F: Copy>(context: *mut c_void) {
        // Native ownership is shared by the graph and any dispatched work.
        unsafe {
            drop(Box::from_raw(context.cast::<F>()));
        }
    }

    Array::try_from_op(|result| unsafe {
        safemlx_sys::mlx_map_cpu_rows(
            result,
            input.as_ptr(),
            output_width,
            T::DTYPE as _,
            stream.as_ptr(),
            Box::into_raw(Box::new(kernel)).cast(),
            Some(apply::<T, F>),
            Some(release::<F>),
        )
    })
}
