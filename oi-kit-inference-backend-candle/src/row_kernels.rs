//! Row-wise routing and integer conversion on native accelerator storage.
use candle_core::{DType, Shape, Tensor as NativeTensor};
use oi_kit_inference_nn::{GroupSelectionOrder, TopKGroupSelectionSpec};
#[cfg(feature = "cuda")]
mod cuda;

#[derive(Clone, Copy)]
enum Stage {
    Softmax,
    Rank,
    TopIndices,
    Greedy,
    Normalize,
    Bfloat16,
    #[cfg(feature = "cuda")]
    Widen,
    #[cfg(feature = "cuda")]
    Narrow,
}

impl Stage {
    fn kernel(self) -> &'static str {
        match self {
            Self::Softmax => "router_softmax",
            Self::Rank => "router_rank",
            Self::TopIndices => "f32_top_indices",
            Self::Greedy => "f32_greedy",
            Self::Normalize => "router_normalize",
            Self::Bfloat16 => "router_bfloat16",
            #[cfg(feature = "cuda")]
            Self::Widen => "router_widen",
            #[cfg(feature = "cuda")]
            Self::Narrow => "router_narrow",
        }
    }
    fn dtype(self) -> DType {
        match self {
            Self::Rank => DType::I32,
            Self::TopIndices | Self::Greedy => DType::U32,
            Self::Bfloat16 => DType::BF16,
            #[cfg(feature = "cuda")]
            Self::Widen => DType::I64,
            #[cfg(feature = "cuda")]
            Self::Narrow => DType::I32,
            _ => DType::F32,
        }
    }
}

struct Rows {
    stage: Stage,
    rows: u32,
    width: u32,
    stride: u32,
    args: [u32; 4],
}

impl Rows {
    fn apply(self, input: &NativeTensor) -> candle_core::Result<NativeTensor> {
        let shape = Shape::from((self.rows as usize, self.stride as usize));
        if self.rows == 0 {
            return NativeTensor::zeros(shape, self.stage.dtype(), input.device());
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if input.device().is_metal() {
            let (kernel, grid, group) =
                if matches!(self.stage, Stage::TopIndices) && self.stride <= 512 {
                    // One group per row. A full merge retains the leading 512
                    // positions and admits the next 512 candidates.
                    let group = self.width.clamp(64, 512).next_power_of_two() as usize / 2;
                    let mut grid = crate::metal::size(group);
                    grid.height = self.rows as usize;
                    ("f32_top_indices_tiled", grid, group)
                } else {
                    (
                        self.stage.kernel(),
                        crate::metal::size(self.rows as usize),
                        32,
                    )
                };
            return crate::metal::Launch {
                kernel,
                shape: &shape,
                dtype: self.stage.dtype(),
                grid,
                group,
            }
            .unary(
                input,
                [
                    self.width,
                    self.stride,
                    self.args[0],
                    self.args[1],
                    self.args[2],
                    self.args[3],
                ],
            );
        }
        #[cfg(feature = "cuda")]
        if input.device().is_cuda() {
            return input.contiguous()?.apply_op1_no_bwd(&self);
        }
        candle_core::bail!("routing kernel requires accelerator storage")
    }

    fn new(input: &NativeTensor, stage: Stage) -> candle_core::Result<Self> {
        let (rows, width) = input.dims2()?;
        if input.dtype() != DType::F32 || width == 0 {
            candle_core::bail!("expected nonempty F32 routing rows");
        }
        let width = i32::try_from(width)? as u32;
        Ok(Self {
            stage,
            width,
            rows: u32::try_from(rows)?,
            stride: width,
            args: [0; 4],
        })
    }
}

#[cfg(feature = "cuda")]
fn cast_cuda_indices(input: &NativeTensor, stage: Stage) -> candle_core::Result<NativeTensor> {
    if input.elem_count() == 0 {
        return NativeTensor::zeros(input.shape(), stage.dtype(), input.device());
    }
    if input.rank() != 2 {
        // Candle has no strided I32 copy on CUDA. Retain the source strides
        // through conversion, even for caller-provided higher-rank views.
        if input.is_contiguous() {
            return cast_cuda_indices(&input.reshape(((), 1))?, stage)?.reshape(input.shape());
        }
        if input.rank() == 1 {
            return cast_cuda_indices(&input.unsqueeze(0)?, stage)?.squeeze(0);
        }
        let planes = (0..input.dim(0)?)
            .map(|i| cast_cuda_indices(&input.narrow(0, i, 1)?.squeeze(0)?, stage))
            .collect::<candle_core::Result<Vec<_>>>()?;
        return NativeTensor::stack(&planes, 0);
    }
    let (rows, width) = input.dims2()?;
    let op = Rows {
        stage,
        rows: u32::try_from(rows)?,
        width: u32::try_from(width)?,
        stride: u32::try_from(width)?,
        args: [
            u32::try_from(input.stride()[0])?,
            u32::try_from(input.stride()[1])?,
            0,
            0,
        ],
    };
    input.apply_op1_no_bwd(&op)
}

#[cfg(feature = "cuda")]
pub(crate) fn cast_indices(
    input: &NativeTensor,
    dtype: DType,
) -> candle_core::Result<NativeTensor> {
    let stage = match (input.dtype(), dtype) {
        (DType::I32, DType::I64) => Stage::Widen,
        (DType::I64, DType::I32) => Stage::Narrow,
        _ => candle_core::bail!("unsupported integer conversion"),
    };
    cast_cuda_indices(input, stage)
}

pub(crate) fn softmax(input: &NativeTensor) -> candle_core::Result<NativeTensor> {
    Rows::new(input, Stage::Softmax)?.apply(input)
}

/// Read one token or validation word from a single nonempty score row.
pub(crate) fn greedy(
    scores: &NativeTensor,
    context: &crate::CandleContext,
) -> candle_core::Result<u32> {
    let mut op = Rows::new(scores, Stage::Greedy)?;
    if op.rows != 1 {
        candle_core::bail!("greedy selection requires one row");
    }
    op.stride = 1;
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if scores.device().is_metal() {
        let mut status = context
            .routing_status
            .lock()
            .map_err(|_| candle_core::Error::Msg("Metal routing lock poisoned".into()))?;
        // Hold the same lock as the selector and queue settlement until the
        // read proves this exact flag is clear. On submission/read failure
        // the flag remains sticky and the scope's normal settlement checks it.
        let scores = scores.contiguous()?;
        let selected = crate::metal::Launch {
            kernel: op.stage.kernel(),
            shape: &().into(),
            dtype: op.stage.dtype(),
            grid: crate::metal::size(256),
            group: 256,
        }
        .binary(
            &scores,
            status.as_ref().unwrap_or(&scores),
            [op.width, u32::from(status.is_some())],
        )?;
        let token = context.read_word::<u32>(&selected)?;
        if token == 0xffff_fffd {
            candle_core::bail!("invalid routing scores or normalization");
        }
        if status.take().is_some() {
            oi_kit_inference_core::performance::implementation("candle.metal.greedy_with_routing");
        }
        return Ok(token);
    }
    let selected = op.apply(scores)?.reshape(())?;
    context.read_word::<u32>(&selected)
}

pub(crate) fn top_indices(
    scores: &NativeTensor,
    count: usize,
) -> candle_core::Result<NativeTensor> {
    let mut op = Rows::new(scores, Stage::TopIndices)?;
    op.stride = u32::try_from(count)?;
    if op.stride == 0 || op.stride > op.width {
        candle_core::bail!("invalid top position count");
    }
    op.apply(scores)
}

pub(crate) fn rank(
    scores: &NativeTensor,
    spec: TopKGroupSelectionSpec,
) -> candle_core::Result<NativeTensor> {
    let mut op = Rows::new(scores, Stage::Rank)?;
    let k = spec.top_k() as u32;
    let groups = spec.selection_partitions() as u32;
    let selected = spec.selected_groups() as u32;
    if groups != selected {
        op.stride = u32::try_from(u64::from(op.width) + 2 * u64::from(groups))?;
    }
    op.args = [
        k,
        groups,
        selected,
        u32::from(spec.order() == GroupSelectionOrder::Ranked),
    ];
    op.apply(scores)?.narrow(1, 0, k as usize)
}

pub(crate) fn normalize(
    input: &NativeTensor,
    spec: TopKGroupSelectionSpec,
) -> candle_core::Result<NativeTensor> {
    let mut op = Rows::new(input, Stage::Normalize)?;
    op.args = [
        u32::from(spec.normalize_selected()),
        spec.normalization_epsilon().to_bits(),
        spec.coefficient_scale().to_bits(),
        0,
    ];
    op.apply(input)
}

pub(crate) fn to_bfloat16(input: &NativeTensor) -> candle_core::Result<NativeTensor> {
    let flat = input.reshape((input.elem_count(), 1))?;
    Rows::new(&flat, Stage::Bfloat16)?
        .apply(&flat)?
        .reshape(input.shape())
}
