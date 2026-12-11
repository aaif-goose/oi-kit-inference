use anyhow::{ensure, Context, Result};
use std::path::Path;

pub(super) fn exercise_deepseek_gguf_draft(
    root: &Path,
    dspark: bool,
    precision: oi_kit_inference_architectures::deepseek::checkpoint::V4GgufDraftPrecision,
) -> Result<()> {
    use oi_kit_inference_architectures::deepseek::{parse_v4_config, v4};
    use super::backend::{Cache, Neural, NativeTensor};
    use oi_kit_inference_gguf::Checkpoint;
    use oi_kit_inference_nn::Tensor;
    use oi_kit_inference_runtime::state::PoolingAttentionState;
    use serde_json::json;
    use std::sync::Arc;

    let mut config = super::packed_profiles::deepseek_v4_config(dspark);
    let fields = config
        .as_object_mut()
        .context("missing V4 fixture config")?;
    fields.remove("quantization_config");
    fields.remove("expert_dtype");
    fields.insert("head_dim".into(), 32.into());
    fields.insert("index_head_dim".into(), 32.into());
    let depth = if dspark { 3 } else { 1 };
    fields.insert("num_nextn_predict_layers".into(), depth.into());
    fields.insert(
        "dspark_markov_rank".into(),
        if dspark {
            32.into()
        } else {
            serde_json::Value::Null
        },
    );
    fields.insert(
        "compress_ratios".into(),
        json!([0, 4, 128]
            .into_iter()
            .chain(std::iter::repeat_n(0, depth))
            .collect::<Vec<_>>()),
    );
    let args = parse_v4_config(&config)?;
    use oi_kit_inference_architectures::deepseek::checkpoint::V4GgufDraftPrecision;
    let (kind, model) = if dspark {
        ("dspark", "DeepSeek-V4-Flash-0731")
    } else {
        ("mtp", "DeepSeek-V4-Flash")
    };
    let encoding = match precision {
        V4GgufDraftPrecision::Bf16 | V4GgufDraftPrecision::Bf16Matrices => "BF16",
        V4GgufDraftPrecision::MxFp4 => "MXFP4",
    };
    super::fixtures::deepseek_draft_gguf(
        &root.join(format!("{kind}-{model}-{encoding}.gguf")),
        &args,
        precision,
    )?;
    let base =
        super::fixtures::deepseek_v4_gguf_with_name(root, super::Encoding::V4GgufMx, Some(model))?;
    let inspection = oi_kit_inference::api::inspect_artifact(
        &oi_kit_inference::api::ArtifactSource::new(&base.checkpoint),
    )?;
    let admitted = inspection
        .architecture_plan()
        .deepseek_gguf_draft()
        .context("facade did not discover the GGUF draft")?;
    ensure!(admitted.precision() == precision);
    let args = admitted.args().clone();
    let draft = admitted.prepare(1).map_err(anyhow::Error::msg)?;
    let primary = Checkpoint::open(&base.checkpoint)?;
    let context = super::backend::open_context()?;
    let (anchor, target_capture, mut verify) = deepseek_target_capture(&primary, &args, &context)?;
    let mut primary = primary.materializer();
    let definition = Arc::new(v4::component_definition(&args, None)?);
    let target_layers = args.num_hidden_layers as usize;
    let layout = v4::state_layout(&args)?.slice(target_layers..target_layers + depth)?;
    let mut model =
        v4::V4Kernel::<Neural>::from_definition(args.clone(), definition, &context)?;
    bind_draft_parameters(model.static_modules_mut(), &context, |name, shape| {
        if dspark && !name.starts_with("mtp.") {
            let physical = match name {
                "embed.weight" => "token_embd.weight",
                "head.weight" => "output.weight",
                "norm.weight" => "output_norm.weight",
                "hc_head_fn" => "output_hc_fn.weight",
                "hc_head_base" => "output_hc_base.weight",
                "hc_head_scale" => "output_hc_scale.weight",
                other => anyhow::bail!("unexpected V4 target static {other}"),
            };
            let values = decode_draft_tensor(&mut primary, physical)?;
            return Ok(NativeTensor::from_f32_slice(&values, shape, &context)?);
        }
        let recipe = draft
            .static_recipe(&args, name)
            .map_err(anyhow::Error::msg)?;
        Ok(super::backend::materialize_recipe(&recipe, draft.source().as_ref(), &context)?)
    })?;
    let mut units = (0..depth)
        .map(|local| {
            let mut unit = model.construct_unit(local + 1, 0, &context)?;
            bind_draft_parameters(&mut unit, &context, |name, _| {
                let recipe = draft
                    .unit_recipe(&args, local, name)
                    .map_err(anyhow::Error::msg)?;
                Ok(super::backend::materialize_recipe(&recipe, draft.source().as_ref(), &context)?)
            })?;
            Ok(unit)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut caches =
        PoolingAttentionState::<Neural, Cache>::device(layout)?;
    let mut proposals = Vec::new();
    let logits = if dspark {
        let mut units = units.into_iter().map(Box::new).collect::<Vec<_>>();
        model.pipeline_prefill_dspark_context(
            &mut units,
            &target_capture,
            caches.as_mut(),
            &context,
        )?;
        model.pipeline_dspark_proposal(&mut units, &anchor, 4, caches.as_mut(), &context)?
    } else {
        use oi_kit_inference_nn::Index;
        let last = target_capture.dim(1) - 1;
        let hidden =
            target_capture.index(&[Index::Full, Index::Range(last, last + 1)], &context)?;
        let mut output = model.pipeline_forward_prediction(
            &mut units[0],
            &hidden,
            &anchor,
            &mut caches.as_mut()[0],
            &context,
        )?;
        for _ in 0..2 {
            let next = greedy_last_token(&output.logits, args.vocab_size, &context)?;
            proposals.push(next.to_i32_vec(&context)?[0] as u32);
            output = model.pipeline_forward_prediction(
                &mut units[0],
                &output.hidden,
                &next,
                &mut caches.as_mut()[0],
                &context,
            )?;
        }
        output.logits
    };
    let scores = logits.to_f32_vec(&context)?;
    ensure!(
        scores.len() == args.vocab_size as usize * if dspark { 4 } else { 1 }
            && scores.iter().all(|v| v.is_finite())
            && scores.iter().any(|v| v.abs() > 1e-6),
        "invalid draft logits for {precision:?} DSpark={dspark}, shape {:?}",
        logits.shape()
    );
    if dspark {
        proposals.extend(
            scores
                .chunks_exact(args.vocab_size as usize)
                .map(greedy_score)
                .collect::<Result<Vec<_>>>()?,
        );
    } else {
        proposals.push(greedy_score(&scores)?);
    }
    let accepted = verify(&base, &proposals)?;
    super::speculative::compare_embedded(&base.checkpoint, if dspark { 4 } else { 1 })?;
    println!(
        "bound {} GGUF companion tensors, evaluated {} draft scores and checked a verification batch of {} proposals ({} accepted)",
        admitted.checkpoint().physical_tensor_count(),
        scores.len(),
        proposals.len(),
        accepted,
    );
    Ok(())
}

fn bind_draft_parameters(
    component: &mut impl oi_kit_inference_nn::Parameterized<
        super::backend::NativeTensor,
    >,
    context: &super::backend::Context,
    mut load: impl FnMut(&str, &[i32]) -> Result<super::backend::NativeTensor>,
) -> Result<()> {
    use super::backend::NativeTensor;
    use oi_kit_inference_nn::{
        publish_parameter_replacements, ParameterMetadata, ParameterVisitor, Tensor,
    };
    use std::collections::BTreeMap;

    #[derive(Default)]
    struct Layout(BTreeMap<String, Vec<i32>>);
    impl<'a> ParameterVisitor<'a, NativeTensor> for Layout {
        fn visit(&mut self, parameter: ParameterMetadata, tensor: &'a NativeTensor) {
            self.0
                .insert(parameter.id.to_string(), tensor.shape().to_vec());
        }
    }
    let mut layout = Layout::default();
    component.visit_parameters(&mut layout);
    let replacements = layout
        .0
        .into_iter()
        .map(|(name, shape)| {
            let value = load(&name, &shape)?;
            ensure!(
                value.shape() == shape
                    && (value.element_type() != Some(oi_kit_inference_nn::TensorElementType::F32)
                        || value.to_f32_vec(context)?.iter().all(|v| v.is_finite())),
                "invalid draft parameter {name}"
            );
            Ok((name, value))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    publish_parameter_replacements(component, &replacements);
    Ok(())
}

fn decode_draft_tensor(
    materializer: &mut oi_kit_inference_gguf::TensorMaterializer,
    name: &str,
) -> Result<Vec<f32>> {
    use oi_kit_inference_gguf::{BlockDecoder, Endian, GgmlType};

    let payload = materializer.raw_tensor(name)?;
    let bytes = payload.data();
    let endian = payload.endian();
    let dtype = payload.descriptor().ggml_type;
    Ok(match (dtype, endian) {
        (GgmlType::F32, Endian::Little) => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect(),
        (GgmlType::Bf16, Endian::Little) => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(|word| half::bf16::from_le_bytes(word).to_f32())
            .collect(),
        _ => {
            let decoder = BlockDecoder::new(dtype, endian)?;
            let mut values = vec![0.0; decoder.output_len(bytes.len())?];
            decoder.decode_into(bytes, &mut values)?;
            values
        }
    })
}

fn greedy_last_token(
    scores: &super::backend::NativeTensor,
    vocabulary: i32,
    context: &super::backend::Context,
) -> Result<super::backend::NativeTensor> {
    use super::backend::NativeTensor;
    use oi_kit_inference_nn::Tensor;

    let scores = scores.to_f32_vec(context)?;
    let row = scores
        .chunks_exact(vocabulary as usize)
        .last()
        .context("missing target row")?;
    let index = greedy_score(row)?;
    Ok(NativeTensor::from_i32_slice(
        &[index as i32],
        &[1, 1],
        context,
    )?)
}

fn greedy_score(row: &[f32]) -> Result<u32> {
    ensure!(row.iter().all(|v| v.is_finite()), "nonfinite score row");
    let (index, _) = row
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .context("empty vocabulary")?;
    Ok(u32::try_from(index)?)
}

fn deepseek_target_capture<'a>(
    checkpoint: &oi_kit_inference_gguf::Checkpoint,
    complete: &oi_kit_inference_architectures::deepseek::V4Args,
    context: &'a super::backend::Context,
) -> Result<(
    super::backend::NativeTensor,
    super::backend::NativeTensor,
    impl FnMut(&super::Fixture, &[u32]) -> Result<usize> + 'a,
)> {
    use oi_kit_inference_architectures::deepseek::{
        mtp::EmbeddedInput, translate_v4_gguf_weight_name, v4,
    };
    use super::backend::{Cache, Neural, NativeTensor};
    use oi_kit_inference_gguf::{Endian, GgmlType};
    use oi_kit_inference_nn::Tensor;
    use oi_kit_inference_runtime::{state::PoolingAttentionState, ResidentRuntime};
    use std::{collections::BTreeMap, sync::Arc};

    let args = complete.prediction_target()?;
    let definition = Arc::new(v4::component_definition(&args, None)?);
    let mut kernel =
        v4::V4Kernel::<Neural>::from_definition(args.clone(), definition, context)?;
    let names = checkpoint
        .tensors()
        .map(|tensor| {
            let key = tensor.descriptor().name.as_str();
            (translate_v4_gguf_weight_name(key), key)
        })
        .collect::<BTreeMap<_, _>>();
    let mut source = checkpoint.materializer();
    let mut load = |name: &str, shape: &[i32]| -> Result<NativeTensor> {
        if let Some((layer, slot)) = name.split_once(".ffn.switch_mlp.") {
            let physical = |suffix| -> Result<_> {
                names
                    .get(&format!("{layer}.ffn.expert_banks.{suffix}.weight"))
                    .copied()
                    .with_context(|| format!("missing {layer} expert tensor {suffix}"))
            };
            if slot.starts_with("gate_up_proj") {
                let gate = decode_draft_tensor(&mut source, physical("w1")?)?;
                let up = decode_draft_tensor(&mut source, physical("w3")?)?;
                let values = fuse_draft_experts(&gate, &up, &args);
                return Ok(NativeTensor::from_f32_slice(&values, shape, context)?);
            }
            ensure!(
                slot.starts_with("down_proj"),
                "unknown routed binding {name}"
            );
            let values = decode_draft_tensor(&mut source, physical("w2")?)?;
            return Ok(NativeTensor::from_f32_slice(&values, shape, context)?);
        }
        let physical = names
            .get(name)
            .with_context(|| format!("missing GGUF target tensor {name}"))?;
        if name.ends_with(".tid2eid") {
            let data = source.raw_tensor(physical)?;
            ensure!(
                data.descriptor().ggml_type == GgmlType::I32 && data.endian() == Endian::Little
            );
            let values = data
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(i32::from_le_bytes)
                .collect::<Vec<_>>();
            return Ok(NativeTensor::from_i32_slice(&values, shape, context)?);
        }
        let values = decode_draft_tensor(&mut source, physical)?;
        Ok(NativeTensor::from_f32_slice(&values, shape, context)?)
    };
    bind_draft_parameters(kernel.static_modules_mut(), context, &mut load)?;
    let mut model = ResidentRuntime::<
        _,
        Neural,
        PoolingAttentionState<Neural, Cache>,
    >::new(kernel.into_model()?, context)?;
    for unit in model.units_mut().iter_mut().flatten() {
        bind_draft_parameters(unit, context, &mut load)?;
    }
    let mut state = PoolingAttentionState::device(v4::state_layout(&args)?)?;
    let prompt = [4, 5, 6, 7, 8];
    let ids = NativeTensor::from_i32_slice(&prompt, &[1, 5], context)?;
    let (logits, forward) = model.forward_with_context(
        EmbeddedInput::Target {
            tokens: &ids,
            mask: None,
        },
        &mut state,
        context,
    )?;
    let capture = forward
        .target_capture()
        .context("V4 target did not publish its draft capture")?
        .clone();
    let anchor = greedy_last_token(&logits, args.vocab_size, context)?;
    let anchor_id = anchor.to_i32_vec(context)?[0] as u32;
    let vocabulary = args.vocab_size as usize;
    let verify = move |fixture: &super::Fixture, proposals: &[u32]| {
        let mut batch = state.fork_prediction_target_state(context)?;
        let tokens = std::iter::once(anchor_id)
            .chain(proposals.iter().copied())
            .map(i32::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let rows = i32::try_from(tokens.len())?;
        let ids = NativeTensor::from_i32_slice(&tokens, &[1, rows], context)?;
        let (logits, _) = {
            // The facade uses decode-row reductions for causal target verification.
            let _projections = NativeTensor::scope_scalar_projections(context, rows);
            model.forward_with_context(
                EmbeddedInput::Target {
                    tokens: &ids,
                    mask: None,
                },
                &mut batch,
                context,
            )?
        };
        let mut target = super::load(&fixture.checkpoint, fixture, true)?;
        let prefill_scores = super::prefill(&mut target, &prompt)?;
        let prefill_row = super::row(&target, prefill_scores, vocabulary)?;
        ensure!(greedy_score(&prefill_row)? == anchor_id);
        let batched = logits.to_f32_vec(context)?;
        ensure!(batched.len() == tokens.len() * vocabulary);
        let mut target_choices = Vec::with_capacity(tokens.len());
        for (&token, row) in tokens.iter().zip(batched.chunks_exact(vocabulary)) {
            let id = super::backend::tokens(&target, &[token])?;
            let scores = super::backend::logits(target.decode(id)?.wait()?).context("missing target decode scores")?;
            let expected = super::row(&target, scores, vocabulary)?;
            let choice = greedy_score(&expected)?;
            let report =
                super::compare_checkpoint_logit_rows(row.to_vec(), expected, 1, vocabulary)?;
            ensure!(
                report.passed && greedy_score(row)? == choice,
                "verification row {} differs from facade decoding: {report:?}",
                target_choices.len(),
            );
            target_choices.push(choice);
        }
        verify_draft(proposals, &target_choices)
    };
    Ok((anchor, capture, verify))
}

fn verify_draft(proposals: &[u32], target_choices: &[u32]) -> Result<usize> {
    use oi_kit_inference_core::generation::{VerificationCursor, VerificationDecision};

    let mut cursor = VerificationCursor::new(proposals.len())?;
    loop {
        let position = cursor.position()?;
        let token = target_choices[position];
        let decision = match proposals.get(position) {
            Some(&proposal) if proposal == token => VerificationDecision::Accept(token),
            Some(_) => VerificationDecision::Replacement(token),
            None => VerificationDecision::Bonus(token),
        };
        cursor.stage(decision, false)?;
        let boundary = cursor.boundary(token)?;
        cursor.commit(token)?;
        if !boundary.continues {
            let plan = cursor.commit_plan()?;
            ensure!(
                plan.committed_tokens == &target_choices[..=position],
                "speculative output differs from sequential target decode"
            );
            return Ok(plan.accepted_proposals);
        }
    }
}

fn fuse_draft_experts(
    gate: &[f32],
    up: &[f32],
    args: &oi_kit_inference_architectures::deepseek::V4Args,
) -> Vec<f32> {
    let per_expert = args.hidden_size as usize * args.moe_intermediate_size as usize;
    gate.chunks_exact(per_expert)
        .zip(up.chunks_exact(per_expert))
        .flat_map(|(gate, up)| gate.iter().chain(up).copied())
        .collect()
}
