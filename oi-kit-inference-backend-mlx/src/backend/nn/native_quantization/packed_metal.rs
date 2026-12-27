use super::*;

thread_local! {
    static QUANTIZE: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static DOT: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static MATRIX_TILE: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
}

const GROUP_TILE_ROWS: i32 = 8;

pub(crate) fn fused_q5_decode(rows: u64, columns: u64) -> bool {
    rows == 1 && (64..=4096).contains(&columns) && columns.is_multiple_of(64)
}

pub(crate) fn dense_q8_matrix_tile(rows: u64) -> bool {
    rows >= GROUP_TILE_ROWS as u64
}

/// One activation on one stream. Only packed-dot projections of this
/// exact activation can reuse its quantization. The lazy graph retains
/// the buffers after all consumers have been built.
pub(crate) struct ProjectionInput<'a> {
    array: &'a Array,
    stream: &'a Stream,
    encoded: Option<ActivationBlocks>,
}

struct ActivationBlocks {
    width: i32,
    matrix_tile: bool,
    values: Vec<Array>,
}

impl<'a> ProjectionInput<'a> {
    pub(crate) fn new(array: &'a Array, stream: &'a Stream) -> Self {
        Self {
            array,
            stream,
            encoded: None,
        }
    }

    pub(crate) fn parts(&self) -> (&'a Array, &'a Stream) {
        (self.array, self.stream)
    }
}

fn q5_decode(
    input: &Array,
    view: &NativeQuantizedTensor,
    blocks: i32,
    shape: &[i32],
    stream: &Stream,
) -> Result<Array, Exception> {
    thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    let groups = (view.rows - 1) / 16 + 1;
    let grid = groups
        .checked_mul(128)
        .ok_or_else(|| Exception::custom("fused Q5_0 projection grid overflows"))?;
    let config = CustomKernelConfig::new()
        .with_template_arg_int("BLOCKS", blocks)
        .with_template_arg_int("OUTPUTS", view.rows)
        .with_template_arg_int("ROW_START", view.row_start)
        .with_grid([grid, 1, 1])
        .with_thread_group([128, 1, 1])
        .with_output_arg(shape, Dtype::Float32);
    KERNEL.with(|cell| {
        let mut kernel = cell.borrow_mut();
        if kernel.is_none() {
            *kernel = Some(MetalKernel::new(
                "gguf_q5_0_fused_decode",
                ["input", "weights"],
                ["out"],
                include_str!("q5_fused_decode.metal"),
                concat!(
                    include_str!("packed_dot.metal"),
                    "\n",
                    include_str!("q8_activation_block.metal")
                ),
                true,
                false,
            )?);
        }
        kernel
            .as_ref()
            .expect("initialized Q5_0 decode kernel")
            .apply_one_device([input, view.storage.bytes()], &config, stream)
    })
}

/// Tiles a dense paired Q8 projection directly from the signed-byte activation
/// blocks. Both operands expand into matrix registers as the tile consumes them.
fn paired_q8_tiles(
    activation: &[Array],
    view: &NativeQuantizedTensor,
    blocks: i32,
    rows: i32,
    shape: &[i32],
    dtype: Dtype,
    stream: &Stream,
) -> Result<Array, Exception> {
    thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    let config = CustomKernelConfig::new()
        .with_template_arg_int("ROWS", rows)
        .with_template_arg_int("OUTPUTS", view.rows)
        .with_template_arg_int("BLOCKS", blocks)
        .with_template_arg_int("ROW_START", view.row_start)
        .with_grid([128, (view.rows - 1) / 32 + 1, (rows - 1) / 8 + 1])
        .with_thread_group([128, 1, 1])
        .with_output_arg(shape, dtype);
    KERNEL.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "paired_q8_matrix_tiles",
                ["codes", "scales", "weights"],
                ["out"],
                include_str!("paired_q8_tiles.metal"),
                "#include <metal_simdgroup_matrix>\n",
                true,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("initialized paired Q8 kernel")
            .apply_one_device(
                [&activation[0], &activation[1], view.storage.bytes()],
                &config,
                stream,
            )
    })
}

// Only explicit packed activation contracts enter this path. Grouped
// weight-only projections use the floating kernels in dispatch.
pub(super) fn linear(
    source: &mut ProjectionInput<'_>,
    view: &storage::NativeQuantizedTensor,
    encoding: GgmlType,
    q8_block_pairs: bool,
) -> Result<Array, Exception> {
    let (input, stream) = source.parts();
    let dtype = dispatch::validate_activation_dtype(input)?;
    let rows = i32::try_from(input.size() / view.columns as usize)
        .map_err(|_| Exception::custom("packed Metal activation row count overflows"))?;
    let mut shape = input.shape().to_vec();
    *shape.last_mut().expect("validated projection width") = view.rows;
    if rows == 0 {
        return safemlx::ops::zeros_dtype(&shape, dtype, stream);
    }
    let (width, bytes) = view.format().block_geometry();
    let blocks = view.columns / width;
    if encoding == GgmlType::Q5_0 && fused_q5_decode(rows as u64, view.columns as u64) {
        return q5_decode(input, view, blocks, &shape, stream);
    }
    let count = rows
        .checked_mul(blocks)
        .ok_or_else(|| Exception::custom("packed Metal activation block count overflows"))?;
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    let scalar_rows =
        (2..=8).contains(&rows) && super::has_scalar_projection_scope(stream.get_index()?);
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    let scalar_rows = false;
    let matrix_tile = encoding == GgmlType::Q8_0
        && !q8_block_pairs
        && !scalar_rows
        && dense_q8_matrix_tile(rows as u64);
    let code_dtype = if matrix_tile {
        Dtype::Float16
    } else {
        Dtype::Int8
    };
    // Block width determines the quantizer and matrix tiling determines
    // code layout and dtype. The packed weight encoding and dot reduction
    // remain independent for every consumer.
    if !source
        .encoded
        .as_ref()
        .is_some_and(|packed| packed.width == width && packed.matrix_tile == matrix_tile)
    {
        let activation = CustomKernelConfig::new()
            .with_template_arg_int("WIDTH", width)
            .with_template_arg_bool("MATRIX_CODES", matrix_tile)
            .with_output_arg([count, width], code_dtype)
            .with_output_arg([count], Dtype::Float32)
            .with_output_arg([count, if width == 32 { 1 } else { 8 }], Dtype::Int32);
        let grid = count
            .checked_mul(if width == 32 { 32 } else { 1 })
            .ok_or_else(|| Exception::custom("packed activation grid overflows"))?;
        let config = activation
            .with_grid([grid, 1, 1])
            .with_thread_group([64, 1, 1]);
        let values = QUANTIZE.with(|cell| {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(activation_kernel()?);
            }
            cell.borrow()
                .as_ref()
                .expect("quantizer initialized")
                .apply_device([input], &config, stream)
        })?;
        oi_kit_inference_core::performance::implementation("mlx.packed_activation_encode");
        source.encoded = Some(ActivationBlocks {
            width,
            matrix_tile,
            values,
        });
    } else {
        oi_kit_inference_core::performance::implementation("mlx.packed_activation_reuse");
    }
    let inputs = &source
        .encoded
        .as_ref()
        .expect("activation blocks initialized")
        .values;
    if q8_block_pairs && rows >= 32 && view.rows >= 32 {
        return paired_q8_tiles(inputs, view, blocks, rows, &shape, dtype, stream);
    }
    if matrix_tile {
        // Dense tiles share each packed weight across rows.
        // SIMD matrix products compute the 32-term integer dots exactly.
        // Four SIMD groups each project an eight-row tile onto sixteen columns.
        const TILE_COLUMNS: i32 = 64;
        let outputs = view.rows;
        let tile_count = (rows - 1) / GROUP_TILE_ROWS + 1;
        let config = CustomKernelConfig::new()
            .with_template_arg_dtype("Code", code_dtype)
            .with_template_arg_int("TILE_COLUMNS", TILE_COLUMNS)
            .with_template_arg_int("ROWS", rows)
            .with_template_arg_int("BLOCKS", blocks)
            .with_template_arg_int("OUTPUTS", outputs)
            .with_template_arg_int("ROW_START", view.row_start)
            .with_thread_group([128, 1, 1])
            .with_grid([128, (outputs - 1) / TILE_COLUMNS + 1, tile_count])
            .with_output_arg(shape, dtype);
        return MATRIX_TILE.with(|cell| {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    "packed_matrix_tiles",
                    ["codes", "scales", "weights"],
                    ["out"],
                    include_str!("packed_matrix_tiles.metal"),
                    concat!(
                        "#include <metal_simdgroup_matrix>\n",
                        include_str!("packed_dot.metal")
                    ),
                    true,
                    false,
                )?);
            }
            cell.borrow()
                .as_ref()
                .expect("initialized packed matrix tile")
                .apply_one_device(
                    [&inputs[0], &inputs[1], view.storage.bytes()],
                    &config,
                    stream,
                )
        });
    }
    let format = match encoding {
        GgmlType::Q5_0 => 0,
        GgmlType::Q8_0 => 1,
        GgmlType::Q4K => 2,
        GgmlType::Q5K => 3,
        GgmlType::Q6K => 4,
        _ => unreachable!("selected integer dot encoding"),
    };
    let row_tile = if (encoding == GgmlType::Q5_0 || q8_block_pairs) && rows >= 2 {
        4
    } else {
        1
    };
    let lanes = match encoding {
        GgmlType::Q4K | GgmlType::Q6K => 32,
        GgmlType::Q5_0 | GgmlType::Q8_0 => 8,
        _ => 1,
    };
    let grid_width = view
        .rows
        .checked_mul(lanes)
        .ok_or_else(|| Exception::custom("packed Metal projection grid overflows"))?;
    let config = CustomKernelConfig::new()
        .with_template_arg_int("FORMAT", format)
        .with_template_arg_int("Q8_BLOCK_PAIRS", i32::from(q8_block_pairs))
        .with_template_arg_int("BLOCKS", blocks)
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_int("BLOCK_BYTES", bytes)
        .with_template_arg_int("ROW_TILE", row_tile)
        .with_template_arg_int("LANES", lanes)
        .with_template_arg_int("ROW_START", view.row_start)
        .with_template_arg_bool(
            "TILE_ARITHMETIC",
            !scalar_rows && matches!(encoding, GgmlType::Q4K | GgmlType::Q6K),
        )
        .with_template_arg_dtype("T", dtype)
        .with_thread_group([64, 1, 1])
        .with_grid([grid_width, (rows - 1) / row_tile + 1, 1])
        .with_output_arg(shape, dtype);
    DOT.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(dot_kernel()?);
        }
        cell.borrow()
            .as_ref()
            .expect("initialized packed dot kernel")
            .apply_one_device(
                [&inputs[0], &inputs[1], &inputs[2], view.storage.bytes()],
                &config,
                stream,
            )
    })
}

fn activation_kernel() -> Result<MetalKernel, Exception> {
    MetalKernel::new(
        "gguf_integer_dot_activations",
        ["input"],
        ["codes", "scales", "sums"],
        r#"
        uint index = thread_position_in_grid.x;
        if (WIDTH == 32) {
            uint block = index / 32;
            float value = float(input[index]);
            float peak = simd_max(isnan(value) ? 0.0f : abs(value));
            float scale = q8_activation_scale(peak);
            if (index % 32 == 0) {
                scales[block] = float(half(scale));
                sums[block] = 0;
            }
            codes[q8_code_index<MATRIX_CODES>(index)] = q8_activation_code(value, q8_activation_inverse(scale));
        } else {
            uint block = index;
            uint start = block * WIDTH;
            float peak = 0.0f;
            for (uint i = 0; i < WIDTH; ++i) {
                float value = float(input[start + i]);
                if (abs(value) > abs(peak)) peak = value;
            }
            float inverse = peak == 0.0f ? 0.0f : metal::precise::divide(-127.0f, peak);
            scales[block] = peak == 0.0f ? 0.0f : metal::precise::divide(1.0f, inverse);
            for (uint group = 0; group < 8; ++group) {
                int sum = 0;
                for (uint j = 0; j < 32; ++j) {
                    uint i = start + group * 32 + j;
                    char code = char(rint(float(input[i]) * inverse));
                    codes[i] = code;
                    sum += int(code);
                }
                sums[block * 8 + group] = sum;
            }
        }
        "#,
        include_str!("q8_activation_block.metal"),
        true,
        false,
    )
}

fn dot_kernel() -> Result<MetalKernel, Exception> {
    MetalKernel::new(
        "gguf_integer_dot_projection",
        ["codes", "scales", "sums", "weights"],
        ["out"],
        r#"
        // Derive extents from the grid and input buffers so different short
        // verification blocks can share the same projection kernel.
        uint outputs = threads_per_grid.x / LANES;
        uint rows = uint(scales_shape[0]) / BLOCKS;
        uint tiled_rows = TILE_ARITHMETIC ? rows / 4 * 4 : 0;
        uint column = thread_position_in_grid.x / LANES;
        uint lane = thread_position_in_grid.x % LANES;
        uint row = thread_position_in_grid.y * ROW_TILE;
        uint offset = row * BLOCKS;
        size_t physical_row = ROW_START + column;
        const device uchar* weights_row = weights + physical_row * BLOCKS * BLOCK_BYTES;
        if (FORMAT == 1 && !Q8_BLOCK_PAIRS) {
            // Eight lanes compute complete Q8_0 block dots. Accumulate their
            // scaled results in block order, as in the matrix tile.
            uint base_lane = thread_position_in_threadgroup.x % 32 - lane;
            float sum = 0.0f;
            for (uint first = 0; first < BLOCKS; first += LANES) {
                uint block = first + lane;
                float dot = 0.0f, scale = 0.0f;
                if (block < BLOCKS) {
                    const device uchar* w = weights_row + block * BLOCK_BYTES;
                    const device int8_t* a = codes + (offset + block) * WIDTH;
                    for (uint j = 0; j < WIDTH; j += 4) {
                        dot += metal::dot(packed_signed4(a + j), packed_signed4(w + 2 + j));
                    }
                    scale = scales[offset + block] * packed_half(w);
                }
                for (uint j = 0; j < LANES && first + j < BLOCKS; ++j) {
                    sum = fma(simd_shuffle(dot, base_lane + j), simd_shuffle(scale, base_lane + j), sum);
                }
            }
            if (lane == 0) out[row * outputs + column] = T(sum);
            return;
        }
        if (Q8_BLOCK_PAIRS || (FORMAT == 0 && LANES == 8)) {
            uint pair = lane % 4;
            uint parity = lane / 4;
            float sums[ROW_TILE] = {};
            uint tile_rows = min(uint(ROW_TILE), uint(rows) - row);
            for (uint block = parity; block < (BLOCKS & ~1u); block += 2) {
                const device uchar* w = weights_row + block * BLOCK_BYTES;
                uint i = offset + block;
                float4 a_weights, b_weights;
                if (FORMAT == 0) {
                    q5_weight_quads(w, pair, a_weights, b_weights);
                } else {
                    a_weights = packed_signed4(w + 2 + pair * 4);
                    b_weights = packed_signed4(w + 18 + pair * 4);
                }
                float weight_scale = packed_half(w);
                for (uint tile = 0; tile < tile_rows; ++tile) {
                    uint activation = i + tile * BLOCKS;
                    const device int8_t* a = codes + activation * WIDTH + pair * 4;
                    float dot = metal::dot(packed_signed4(a), a_weights) +
                                metal::dot(packed_signed4(a + 16), b_weights);
                    sums[tile] = fma(dot, scales[activation] * weight_scale, sums[tile]);
                }
            }
            for (uint tile = 0; tile < tile_rows; ++tile) {
                float sum = sums[tile];
                float pair_sum = sum + simd_shuffle_down(sum, 1);
                float quad_sum = pair_sum + simd_shuffle_down(pair_sum, 2);
                sum = quad_sum + simd_shuffle_down(quad_sum, 4);
                if (lane == 0) {
                    if (BLOCKS % 2 != 0) {
                        uint block = BLOCKS - 1;
                        const device uchar* w = weights_row + block * BLOCK_BYTES;
                        uint i = offset + tile * BLOCKS + block;
                        int4 dots = pair_dots(codes + i * WIDTH, w, FORMAT == 1);
                        sum = fma(float(dots.x + dots.y + dots.z + dots.w), scales[i] * packed_half(w), sum);
                    }
                    out[(row + tile) * outputs + column] = T(sum);
                }
            }
            return;
        }
        if (LANES == 32 && (FORMAT == 2 || FORMAT == 4)) {
            float sum = 0.0f;
            for (uint block = 0; block < BLOCKS; ++block) {
                device const uchar* w = weights_row + block * BLOCK_BYTES;
                uint i = offset + block;
                device const int8_t* a = codes + i * WIDTH;
                if (FORMAT == 2) {
                    sum = min_k_block<true>(a, scales[i], sums + i * 8, w, false, sum, lane);
                } else {
                    int local = 0;
                    for (uint group = 0; group < 8; ++group) {
                        int code = q6_code(w, group / 4, group % 4, lane);
                        int multiplier = int(as_type<char>(w[192 + 2 * group + lane / 16]));
                        local += code * int(a[group * 32 + lane]) * multiplier;
                    }
                    float dot = float(simd_sum(local));
                    float scale = scales[i] * packed_half(w + 208);
                    sum = row < tiled_rows ? fma(dot, scale, sum) : sum + dot * scale;
                }
            }
            if (lane == 0) out[row * outputs + column] = T(sum);
            return;
        }
        float sum = 0.0f;
        if (FORMAT == 0) {
            float4 even = 0.0f;
            float4 odd = 0.0f;
            uint b = 0;
            for (; b + 1 < BLOCKS; b += 2) {
                const device uchar* w = weights_row + b * BLOCK_BYTES;
                uint i = offset + b;
                even = fma(float4(pair_dots(codes + i * WIDTH, w, false)), scales[i] * packed_half(w), even);
                odd = fma(float4(pair_dots(codes + (i + 1) * WIDTH, w + BLOCK_BYTES, false)),
                          scales[i + 1] * packed_half(w + BLOCK_BYTES), odd);
            }
            sum = ((even.x + even.y) + (even.z + even.w)) +
                  ((odd.x + odd.y) + (odd.z + odd.w));
            if (b < BLOCKS) {
                const device uchar* w = weights_row + b * BLOCK_BYTES;
                uint i = offset + b;
                int4 dots = pair_dots(codes + i * WIDTH, w, false);
                sum = fma(float(dots.x + dots.y + dots.z + dots.w), scales[i] * packed_half(w), sum);
            }
        } else {
            for (uint b = 0; b < BLOCKS; ++b) {
                const device uchar* w = weights_row + b * BLOCK_BYTES;
                uint i = offset + b;
                const device int8_t* a = codes + i * WIDTH;
                if (FORMAT == 4) {
                    sum = q6_k_block(a, scales[i], w, row < tiled_rows, sum);
                } else {
                    sum = min_k_block(a, scales[i], sums + i * 8, w, FORMAT == 3, sum);
                }
            }
        }
        out[row * outputs + column] = T(sum);
        "#,
        include_str!("packed_dot.metal"),
        true,
        false,
    )
}
