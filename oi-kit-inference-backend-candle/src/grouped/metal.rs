//! Compact sigmoid routing and device-resident selected expert outputs.
use super::*;
use crate::metal::Launch;
use oi_kit_inference_nn::GroupSelectionOrder;

pub(super) fn select(
    selector: &CandleSelector,
    logits: &CandleTensor,
    input_dtype: DType,
    context: &CandleContext,
) -> Result<Option<GroupSelection<CandleTensor>>, Error> {
    let spec = selector.spec.selection();
    let policy = selector.spec.arithmetic();
    let score_dtype = routing_dtype(policy.scores, input_dtype, logits.value.dtype());
    let [tokens, slots] = selector.output_shape(logits)?;
    let width = spec.group_count() as usize;
    // The local scratch in of32_select holds one unpartitioned bank and
    // sixteen selected scores. Preserve the general path for other policies.
    if tokens == 0
        || width > 256
        || slots > 16
        || spec.selection_partitions() != spec.selected_groups()
        || spec.scoring() != GroupScoring::Sigmoid
        || score_dtype != DType::F32
        || selector.coefficient_scale.is_some()
    {
        return Ok(None);
    }
    let correction = selector.correction.as_ref().map(|b| &b.as_ref().value);
    if correction.is_some_and(|b| {
        !matches!(b.dtype(), DType::F32 | DType::BF16 | DType::F16) || b.dims() != [width]
    }) {
        return Ok(None);
    }
    let values = CandleTensor::wrap(logits.value.to_dtype(DType::F32))?;
    let bias = correction
        .unwrap_or(&values.value)
        .to_dtype(DType::F32)
        .map_err(Error::other_source)?;
    let output = Launch::ordered("of32_select", &(3, tokens, slots).into(), tokens, 1)
        .binary(
            &values.value,
            &bias,
            [
                width as u32,
                slots as u32,
                selector.spec.uses_ordered_f32_routing() as u32,
                (spec.order() == GroupSelectionOrder::Ranked) as u32,
                correction.is_some() as u32,
                spec.normalize_selected() as u32,
                spec.normalization_epsilon().to_bits(),
                spec.coefficient_scale().to_bits(),
            ],
        )
        .map_err(Error::other_source)?;
    // Keep the control dependency on the queue. An invalid row produces
    // safe indices and a sticky error checked at the next completion.
    let mut status = context
        .routing_status
        .lock()
        .map_err(|_| Error::backend("Metal routing lock poisoned"))?;
    let previous = match status.as_ref() {
        Some(flag) => flag.clone(),
        None => NativeTensor::new(0i32, &context.device).map_err(Error::other_source)?,
    };
    let count = tokens * slots;
    let size = count + width + 1;
    let info = Launch {
        dtype: DType::I32,
        ..Launch::ordered("of32_route_info", &size.into(), size, 1)
    }
    .binary(
        &output,
        &previous,
        [width as u32, u32::try_from(count).map_err(Error::from)?],
    )
    .map_err(Error::other_source)?;
    *status = Some(
        info.get(0)
            .and_then(|v| v.force_contiguous())
            .map_err(Error::other_source)?,
    );
    drop(status);
    let mut indices = CandleTensor::wrap(
        info.narrow(0, width + 1, count)
            .and_then(|v| v.reshape((tokens, slots))),
    )?;
    indices.route_counts = Some(info.narrow(0, 1, width).map_err(Error::other_source)?);
    let selected = CandleTensor::wrap(output.get(1))?;
    let dtype = routing_dtype(policy.coefficients, input_dtype, DType::F32);
    let coefficients = CandleTensor::wrap(output.get(2).and_then(|v| v.to_dtype(dtype)))?;
    Ok(Some(GroupSelection::new(indices, selected, coefficients)))
}

/// Rows are concatenated in expert order. A slot-to-row map permits one
/// weighted reduction without copying the products into selection order.
pub(super) struct Products {
    pub rows: NativeTensor,
    pub positions: Vec<u32>,
}

impl Products {
    pub fn uncombined(
        self,
        shape: (usize, usize, usize),
        dtype: DType,
    ) -> candle_core::Result<NativeTensor> {
        let map = NativeTensor::from_vec(self.positions, shape.0 * shape.1, self.rows.device())?;
        self.rows
            .index_select(&map, 0)?
            .reshape(shape)?
            .to_dtype(dtype)
    }

    pub fn reduce(
        self,
        ids: &[i32],
        coefficients: &NativeTensor,
        shape: &[usize],
        dtype: DType,
        slots: usize,
        sequential: bool,
    ) -> candle_core::Result<NativeTensor> {
        if coefficients.elem_count() != ids.len() || self.positions.len() != ids.len() {
            candle_core::bail!("grouped output and coefficients differ in route count");
        }
        let mut routes = Vec::with_capacity(ids.len() * 2);
        let mut order: Vec<_> = (0..slots).collect();
        for (token, groups) in ids.chunks_exact(slots).enumerate() {
            if sequential {
                order.sort_unstable_by_key(|&slot| (groups[slot], slot));
            }
            for &slot in &order {
                let index = token * slots + slot;
                routes.extend([self.positions[index], u32::try_from(index)?]);
            }
        }
        let routes = NativeTensor::from_vec(routes, (ids.len(), 2), self.rows.device())?;
        let mode = match (sequential, dtype) {
            (true, DType::F16) => 1,
            (true, DType::BF16) => 2,
            _ => 0,
        };
        let width = self.rows.dim(1)?;
        Launch {
            kernel: "router_combine",
            shape: &shape.into(),
            dtype: DType::F32,
            grid: objc2_metal::MTLSize {
                width,
                height: ids.len() / slots,
                depth: 1,
            },
            group: 32,
        }
        .ternary(
            &self.rows,
            &coefficients.to_dtype(DType::F32)?,
            &routes,
            [u32::try_from(slots)?, mode],
        )?
        .to_dtype(dtype)
    }
}

/// Resolve a resident bank once, without gathering a weight copy per route.
struct Bank<'a> {
    weights: &'a NativeTensor,
    kernel: &'static str,
    columns: usize,
    outputs: usize,
    format: [u32; 3],
}

impl<'a> Bank<'a> {
    fn new(
        projection: &'a GroupedProjection,
        groups: usize,
        columns: usize,
        outputs: usize,
        dtype: DType,
    ) -> Option<Self> {
        if projection.bias.is_some() || projection.words.is_some() || projection.block.is_some() {
            return None;
        }
        let weights = &*projection.weight.as_ref().value;
        let (kernel, stride, format) = match &projection.packed {
            None if dtype == DType::BF16 && weights.dtype() == DType::BF16 => {
                let [aligned, tail] = oi_kit_inference_nn::arithmetic::bf16_row_block_ends(columns);
                ("indexed_bf16", columns, [0, aligned as u32, tail as u32])
            }
            _ if dtype != DType::F32 => return None,
            Some(matrix) if weights.dtype() == DType::U8 => {
                let (id, width, bytes, ordered) = matrix.indexed_geometry()?;
                if !columns.is_multiple_of(width) {
                    return None;
                }
                let kernel = if ordered {
                    "indexed_iq4"
                } else {
                    "indexed_packed"
                };
                (
                    kernel,
                    columns / width * bytes,
                    [id, width as u32, bytes as u32],
                )
            }
            None if matches!(weights.dtype(), DType::F32 | DType::BF16) => (
                "indexed_dense",
                columns,
                [
                    (weights.dtype() == DType::BF16) as u32,
                    crate::matmul::scalar_projections() as u32,
                    0,
                ],
            ),
            _ => return None,
        };
        if !weights.is_contiguous() || weights.dims() != [groups, outputs, stride] {
            return None;
        }
        Some(Self {
            weights,
            kernel,
            columns,
            outputs,
            format,
        })
    }

    fn project(
        &self,
        input: &NativeTensor,
        ids: &NativeTensor,
        counts: &NativeTensor,
        repeat: usize,
    ) -> candle_core::Result<NativeTensor> {
        let routes = ids.elem_count();
        if (self.kernel == "indexed_bf16" && input.dtype() != DType::BF16)
            || (self.kernel != "indexed_bf16" && input.dtype() != DType::F32)
            || input.elem_count() != (routes / repeat) * self.columns
            || !input.device().same_device(self.weights.device())
        {
            candle_core::bail!("invalid indexed projection input");
        }
        let [format, width, bytes] = self.format;
        let lanes = if matches!(self.kernel, "indexed_packed" | "indexed_bf16") {
            32
        } else {
            1
        };
        Launch {
            dtype: input.dtype(),
            ..Launch::ordered(
                self.kernel,
                &(routes, self.outputs).into(),
                self.outputs * lanes,
                routes,
            )
        }
        .quaternary(
            [input, self.weights, ids, counts],
            [
                self.columns as u32,
                repeat as u32,
                format,
                width,
                bytes,
                counts.elem_count() as u32,
            ],
        )
    }
}

/// Preserve selection order across both projections. The activation policy
/// remains shared with ordinary grouped execution.
pub(super) fn indexed(
    groups: &CandleGatedProductGroups,
    input: &CandleTensor,
    selection: &GroupSelection<CandleTensor>,
    context: &CandleContext,
    combine: bool,
) -> Result<Option<CandleTensor>, Error> {
    let ids = selection.group_indices();
    let (Some(counts), Some(bank)) = (&ids.route_counts, &groups.packed) else {
        return Ok(None);
    };
    let geometry = groups.geometry();
    let hidden = groups.spec.intermediate_dimensions() as usize;
    let (tokens, slots) = ids.value.dims2().map_err(Error::other_source)?;
    let coefficients = &selection.coefficients().value;
    let dtype = input.value.dtype();
    if slots == 0
        || slots > 16
        || !matches!(dtype, DType::F32 | DType::BF16)
        || input.value.rank() < 2
        || input.value.dims().last() != Some(&geometry.input)
        || tokens != input.value.elem_count() / geometry.input
        || counts.elem_count() != geometry.groups
        || ids.value.dims() != coefficients.dims()
        || !ids.value.device().same_device(input.value.device())
        || !coefficients.device().same_device(input.value.device())
    {
        return Ok(None);
    }
    let (Some(gate_up), Some(down)) = (
        Bank::new(
            &bank.gate_up,
            geometry.groups,
            geometry.input,
            2 * hidden,
            dtype,
        ),
        Bank::new(&bank.down, geometry.groups, hidden, geometry.output, dtype),
    ) else {
        return Ok(None);
    };
    let ids = &ids.value;
    let pair = gate_up
        .project(&input.value, ids, counts, slots)
        .map_err(Error::other_source)?;
    let gate = CandleTensor::wrap(pair.narrow(1, 0, hidden))?;
    let up = CandleTensor::wrap(pair.narrow(1, hidden, hidden))?;
    let activated = operators::gated_product(&gate, &up, groups.spec.policy(), context)?;
    let products = down
        .project(&activated.value, ids, counts, 1)
        .map_err(Error::other_source)?;
    if !combine {
        return CandleTensor::wrap(products.reshape((tokens, slots, geometry.output))).map(Some);
    }
    let mut shape = input.value.dims().to_vec();
    *shape.last_mut().ok_or_else(unavailable)? = geometry.output;
    let sequential = geometry.reduction == GroupReduction::SequentialGroupOrder;
    CandleTensor::wrap(
        Launch::ordered("indexed_combine", &shape.into(), geometry.output, tokens)
            .ternary(
                &products.to_dtype(DType::F32).map_err(Error::other_source)?,
                &coefficients
                    .to_dtype(DType::F32)
                    .map_err(Error::other_source)?,
                ids,
                [
                    slots as u32,
                    sequential as u32,
                    if sequential && dtype == DType::BF16 {
                        2
                    } else {
                        0
                    },
                ],
            )
            .and_then(|v| v.to_dtype(dtype)),
    )
    .map(Some)
}
