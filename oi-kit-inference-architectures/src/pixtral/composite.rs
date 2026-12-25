//! Decoder-independent image traversal and interleaving.
use super::{
    input::InputPartPlan,
    vision::{ImageEmbedding, ImageInput, ImageState},
};
use crate::composite_execution::PreparedCompositeInput;
use oi_kit_inference_core::decoding::AttentionInvocation;
use oi_kit_inference_nn::{DistributedNeuralBackend, Error, Index, Tensor};
use oi_kit_inference_runtime::LayeredForwardState;
pub(crate) struct Segment<T> {
    pub(crate) tokens: T,
    pub(crate) projected: Option<T>,
    pub(crate) image: Option<(i32, i32, bool)>,
}
/// Retained invocation products; image processing does not modify the text cache.
pub struct ForwardContext<T, C> {
    pub(crate) tokens: T,
    pub(crate) segments: Vec<Segment<T>>,
    pub(crate) image_initial: Option<T>,
    pub(crate) image_state: Option<ImageState<T>>,
    pub(crate) image_output: Option<T>,
    pub(crate) text: Option<C>,
    pub(crate) invocation: AttentionInvocation,
}
pub(crate) fn prepare<B: DistributedNeuralBackend, C>(
    config: &impl super::ImageConfiguration,
    hidden: i32,
    embedding: Option<&mut ImageEmbedding<B>>,
    input: PreparedCompositeInput<'_, B::Tensor, InputPartPlan>,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<LayeredForwardState<B::Tensor, ForwardContext<B::Tensor, C>>, Error> {
    let PreparedSegments {
        tokens,
        segments,
        patches,
        grids,
        invocation,
    } = prepare_segments(config.image_config()?.spatial_merge_size, input, context)?;
    let (image_initial, image_state) = if patches.is_empty() {
        (None, None)
    } else if let Some(embedding) = embedding {
        let patches = B::Tensor::concatenate(&patches, 0, context)?;
        let (hidden, state) = embedding.begin(
            ImageInput {
                patches: &patches,
                grids: &grids,
            },
            context,
        )?;
        (Some(hidden), Some(state))
    } else {
        (None, Some(ImageState::prepare(config, &grids, context)?))
    };
    let hidden = B::Tensor::full_f32(0.0, &[1, tokens.dim(1), hidden], context)?;
    Ok(LayeredForwardState {
        hidden,
        context: ForwardContext {
            tokens,
            segments,
            image_initial,
            image_state,
            image_output: None,
            text: None,
            invocation,
        },
    })
}
pub(crate) fn invocation<T: Tensor>(
    config: &super::input::Geometry<'_>,
    adapter_rank: Option<i32>,
    group: usize,
    input: PreparedCompositeInput<'_, T, InputPartPlan>,
    tensor_partitions: usize,
    stage_units: &[std::ops::Range<usize>],
) -> Result<crate::composite_execution::CompositeGroupInvocation, String> {
    use crate::composite_execution::{
        CompositeContinuationGeometry, CompositeGroupInvocation, CompositeGroupUse,
        CompositeTensorCollective,
    };
    let active = {
        group == 2
            || ((group == 0 || group == 1)
                && input
                    .admitted()
                    .parts()
                    .iter()
                    .any(|part| matches!(part, InputPartPlan::Image { native: true, .. })))
    };
    let mode = if active {
        CompositeGroupUse::Execute
    } else {
        CompositeGroupUse::Bypassed
    };
    let boundary_sequence = (|| -> Result<i32, String> {
        let positions = if group == 0 {
            return native_patch_positions(input);
        } else if group == 1 {
            input
                .admitted()
                .parts()
                .iter()
                .filter_map(|part| match part {
                    InputPartPlan::Image {
                        grid, native: true, ..
                    } => Some(
                        (grid.0 as u64) * (grid.1 as u64)
                            / u64::from(config.spatial_merge_size).pow(2),
                    ),
                    _ => None,
                })
                .sum()
        } else {
            input.admitted().decoder_positions()
        };
        i32::try_from(positions).map_err(|_| "group boundary extent exceeds i32".into())
    })()?;
    let continuation = if active {
        (|| -> Result<Option<CompositeContinuationGeometry>, String> {
            if group != 0 {
                return Ok(None);
            }
            let patches = native_patch_positions(input)?;
            Ok((patches > 0).then(|| {
                CompositeContinuationGeometry::Uniform(vec![
                    1,
                    patches,
                    config.vision.as_ref().expect("validated tower").hidden_size,
                ])
            }))
        })()?
    } else {
        None
    };
    let collective_waves = (|| -> Result<Option<Vec<Vec<CompositeTensorCollective>>>, String> {
        let pipeline_stages = stage_units.len();
        if tensor_partitions <= 1 {
            return Ok(None);
        }
        if group == 2 {
            let sequence = i32::try_from(input.admitted().decoder_positions())
                .map_err(|_| "decoder sequence exceeds i32")?;
            let width = config.hidden;
            let vocabulary = config.vocab;
            let counts = (0..tensor_partitions)
                .map(|rank| {
                    oi_kit_inference_core::balanced_contiguous_range(
                        vocabulary,
                        tensor_partitions,
                        rank,
                        false,
                    )
                    .map(|range| range.len())
                    .map_err(|error| error.to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
            let last = config.layers;
            return Ok(Some(
                stage_units
                    .iter()
                    .map(|range| {
                        let mut operations = Vec::new();
                        if !range.is_empty() && range.start == 0 {
                            operations.push(CompositeTensorCollective::Sum {
                                shape: vec![1, sequence, width],
                            });
                        }
                        for _ in range.clone() {
                            operations.push(CompositeTensorCollective::Sum {
                                shape: vec![1, sequence, width],
                            });
                            if input.attention_invocation().is_some_and(|invocation| {
                                invocation.adapters
                                    == oi_kit_inference_core::decoding::AdapterScope::Draft
                            }) {
                                if let Some(rank) = adapter_rank {
                                    operations.push(CompositeTensorCollective::Sum {
                                        shape: vec![1, sequence, rank],
                                    });
                                }
                            }
                            operations.push(CompositeTensorCollective::Sum {
                                shape: vec![1, sequence, width],
                            });
                        }
                        if !range.is_empty() && range.end == last {
                            operations.push(CompositeTensorCollective::Gather {
                                shape: vec![1, sequence, vocabulary as i32],
                                counts: counts.clone(),
                                axis: 2,
                            });
                        }
                        operations
                    })
                    .collect(),
            ));
        }
        if group != 0 {
            return Ok(None);
        }
        if pipeline_stages == 0 {
            return Err("Pixtral collective schedule requires a positive stage count".into());
        }
        let patches = native_patch_positions(input)?;
        let vision = config
            .vision
            .as_ref()
            .ok_or("Pixtral schedule has no vision geometry")?;
        let mut stages = Vec::with_capacity(pipeline_stages);
        for layers in &stage_units[..pipeline_stages] {
            let operations = if patches == 0 {
                Vec::new()
            } else {
                vec![
                    CompositeTensorCollective::Sum {
                        shape: vec![1, patches, vision.hidden_size],
                    };
                    2 * layers.len()
                ]
            };
            stages.push(operations);
        }
        Ok(Some(stages))
    })()?;
    Ok(CompositeGroupInvocation {
        mode,
        boundary_sequence,
        continuation,
        collective_waves,
    })
}

pub(crate) fn native_patch_positions<T: oi_kit_inference_nn::Tensor>(
    input: PreparedCompositeInput<'_, T, InputPartPlan>,
) -> Result<i32, String> {
    let patches = input
        .admitted()
        .parts()
        .iter()
        .filter_map(|part| match part {
            InputPartPlan::Image {
                grid, native: true, ..
            } => Some((grid.0 as u64) * (grid.1 as u64)),
            _ => None,
        })
        .try_fold(0u64, |total, count| total.checked_add(count))
        .ok_or("image patch count overflow")?;
    i32::try_from(patches).map_err(|_| "image continuation exceeds i32".into())
}

pub(crate) struct PreparedSegments<T> {
    pub(crate) tokens: T,
    pub(crate) segments: Vec<Segment<T>>,
    pub(crate) patches: Vec<T>,
    pub(crate) grids: Vec<(i32, i32)>,
    pub(crate) invocation: AttentionInvocation,
}
pub(crate) fn prepare_segments<T: Tensor>(
    spatial_merge_size: u32,
    input: PreparedCompositeInput<'_, T, InputPartPlan>,
    context: &T::Context,
) -> Result<PreparedSegments<T>, Error> {
    let invocation = input
        .attention_invocation()
        .unwrap_or(if input.refinement().is_some() {
            AttentionInvocation::DIFFUSION
        } else {
            AttentionInvocation::CAUSAL
        });
    if ![
        AttentionInvocation::CAUSAL,
        AttentionInvocation::DIFFUSION,
        AttentionInvocation::DRAFT,
    ]
    .contains(&invocation)
        || input.refinement().flatten().is_some()
        || (input.refinement().is_some() && invocation == AttentionInvocation::CAUSAL)
    {
        return Err(Error::backend("invalid masked composite invocation"));
    }
    let mut segments = Vec::new();
    let mut patches = Vec::new();
    let mut grids = Vec::new();
    for (part, plan) in input
        .prepared()
        .parts()
        .iter()
        .zip(input.admitted().parts())
    {
        let tokens = plan.token_ids(part, context)?;
        let segment = match plan {
            InputPartPlan::TextTokens { .. } => Segment {
                tokens,
                projected: None,
                image: None,
            },
            InputPartPlan::TextEmbeddings { .. } => Segment {
                tokens,
                projected: Some(part.payload().value().clone()),
                image: None,
            },
            InputPartPlan::Image { grid, native, .. } => {
                if invocation != AttentionInvocation::CAUSAL {
                    return Err(Error::backend(
                        "image preparation requires a causal context invocation",
                    ));
                }
                if *native {
                    patches.push(part.payload().value().clone());
                    grids.push(*grid);
                }
                Segment {
                    tokens,
                    projected: (!native).then(|| part.payload().value().clone()),
                    image: Some((
                        grid.0 / spatial_merge_size as i32,
                        grid.1 / spatial_merge_size as i32,
                        *native,
                    )),
                }
            }
        };
        segments.push(segment);
    }
    let tokens = T::concatenate(
        &segments
            .iter()
            .map(|segment| segment.tokens.clone())
            .collect::<Vec<_>>(),
        1,
        context,
    )?;
    Ok(PreparedSegments {
        tokens,
        segments,
        patches,
        grids,
        invocation,
    })
}

pub(crate) fn assemble_embeddings<T: Tensor, C>(
    forward: &ForwardContext<T, C>,
    embedded: &T,
    context: &T::Context,
) -> Result<T, Error> {
    let slice = |tensor: &T, start, end| {
        tensor.index(
            &[Index::Full, Index::Range(start, end), Index::Full],
            context,
        )
    };
    let mut token_offset = 0;
    let mut image_offset = 0;
    let mut values = Vec::new();
    let text_element = embedded
        .element_type()
        .ok_or_else(|| Error::backend("unknown text embedding precision during image placement"))?;
    for segment in &forward.segments {
        let positions = segment.tokens.dim(1);
        if let Some((rows, columns, native)) = segment.image {
            let projected = if native {
                forward.image_output.as_ref().ok_or_else(|| {
                    Error::backend("image group has no completed projector output")
                })?
            } else {
                segment
                    .projected
                    .as_ref()
                    .ok_or_else(|| Error::backend("projected image has no payload"))?
            };
            let start = if native { image_offset } else { 0 };
            let prefix = positions - rows * (columns + 1);
            if prefix == 1 {
                values.push(slice(embedded, token_offset, token_offset + 1)?);
            } else if prefix != 0 {
                return Err(Error::backend("invalid Pixtral image span"));
            }
            for row in 0..rows {
                values.push(
                    slice(
                        projected,
                        start + row * columns,
                        start + (row + 1) * columns,
                    )?
                    .cast_float(text_element, context)?,
                );
                let marker = token_offset + prefix + row * (columns + 1) + columns;
                values.push(slice(embedded, marker, marker + 1)?);
            }
            if native {
                image_offset += rows * columns;
            }
        } else if let Some(projected) = &segment.projected {
            values.push(projected.cast_float(text_element, context)?);
        } else {
            values.push(slice(embedded, token_offset, token_offset + positions)?);
        }
        token_offset += positions;
    }
    T::concatenate(&values, 1, context)
}

/// Cold transport geometry across the tower, projector and shared text boundaries.
pub(crate) fn group_boundary_schema(
    config: &super::input::Geometry<'_>,
    source: usize,
    destination: usize,
) -> Result<oi_kit_inference_runtime::BoundaryWireSchema, Error> {
    use oi_kit_inference_runtime::{BoundaryTensorSpec, BoundaryWireSchema};
    let (identity, width) = match (source, destination) {
        (0, 0) => (
            if config.causal {
                "mistral3.vision_continuation"
            } else {
                "nemotron_labs_diffusion.vision_continuation"
            },
            config
                .vision
                .as_ref()
                .ok_or_else(|| Error::backend("vision boundary has no tower"))?
                .hidden_size,
        ),
        (0, 1) => (
            if config.causal {
                "mistral3.vision_to_projection"
            } else {
                "nemotron_labs_diffusion.vision_to_projection"
            },
            config
                .vision
                .as_ref()
                .ok_or_else(|| Error::backend("vision boundary has no tower"))?
                .hidden_size,
        ),
        (1, 2) => (
            if config.causal {
                "mistral3.projection_to_text"
            } else {
                "nemotron_labs_diffusion.projection_to_text"
            },
            config.hidden,
        ),
        _ => return Err(Error::backend("invalid image pipeline boundary")),
    };
    BoundaryWireSchema::new(
        identity,
        BoundaryTensorSpec::primary_activation(width),
        [BoundaryTensorSpec::new(
            "activation_precision",
            [oi_kit_inference_runtime::BoundaryTensorDimension::Fixed(1)],
            oi_kit_inference_core::communication::BoundaryTensorDtype::Int32,
        )],
    )
    .map_err(Error::backend)
}

pub(crate) fn encode_image_boundary<T: Tensor>(
    source: usize,
    schema: &oi_kit_inference_runtime::ResolvedBoundaryWireSchema,
    hidden: &T,
    context: &T::Context,
) -> Result<Option<Vec<oi_kit_inference_runtime::ArchitectureBoundaryValue<T>>>, Error> {
    if source == 2 {
        return Ok(None);
    }
    let precision = T::from_i32_slice(&[crate::transport::precision_code(hidden)?], &[1], context)?;
    Ok(Some(vec![
        oi_kit_inference_runtime::ArchitectureBoundaryValue::new(
            schema.primary().role(),
            hidden.clone(),
        )
        .map_err(Error::backend)?,
        oi_kit_inference_runtime::ArchitectureBoundaryValue::new("activation_precision", precision)
            .map_err(Error::backend)?,
    ]))
}
pub(crate) fn accept_image_boundary<T: Tensor>(
    source: usize,
    values: Vec<T>,
    context: &T::Context,
) -> Result<Option<T>, Error> {
    if source == 2 {
        return Ok(None);
    }
    let mut values = values.into_iter();
    let hidden = values
        .next()
        .ok_or_else(|| Error::backend("image boundary has no activation"))?;
    let precision = values
        .next()
        .ok_or_else(|| Error::backend("image boundary has no precision"))?;
    if values.next().is_some()
        || precision.shape() != [1]
        || precision.element_type() != Some(oi_kit_inference_nn::TensorElementType::I32)
    {
        return Err(Error::backend(
            "image boundary has invalid precision geometry",
        ));
    }
    let precision = precision.to_i32_vec(context)?;
    let element = crate::transport::precision_from_code(
        *precision
            .first()
            .ok_or_else(|| Error::backend("image boundary has empty precision"))?,
    )?;
    hidden.cast_float(element, context).map(Some)
}
pub(crate) fn resolve_group_boundary(
    config: &super::input::Geometry<'_>,
    source: usize,
    destination: usize,
    selected: &oi_kit_inference_runtime::ResolvedBoundaryWireSchema,
    batch: i32,
    sequence: i32,
    continuation: Option<(i32, i32)>,
) -> Result<Option<oi_kit_inference_runtime::ResolvedBoundaryWireSchema>, Error> {
    if source == 2 {
        return Ok(None);
    }
    let schema = group_boundary_schema(config, source, destination)?;
    if schema.identity() != selected.identity() {
        return Err(Error::backend(
            "image boundary differs from selected transport authority",
        ));
    }
    let sequence = continuation.map_or(sequence, |(length, _)| length);
    schema
        .resolve(batch, sequence)
        .map(Some)
        .map_err(Error::backend)
}
