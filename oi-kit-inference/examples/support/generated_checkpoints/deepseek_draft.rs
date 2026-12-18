use anyhow::{ensure, Context, Result};
use std::path::Path;

const TARGET_PROMPT: [i32; 5] = [4, 5, 6, 7, 8];

pub(super) fn exercise_deepseek_gguf_draft(
    root: &Path,
    dspark: bool,
    precision: oi_kit_inference_architectures::deepseek::checkpoint::V4GgufDraftPrecision,
) -> Result<()> {
    use super::backend::{Cache, NativeTensor, Neural};
    use oi_kit_inference_architectures::deepseek::{parse_v4_config, v4};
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
    let (anchor, target_capture) = deepseek_target_capture(&primary, &args, &context)?;
    let mut primary = primary.materializer();
    let definition = Arc::new(v4::component_definition(&args, None)?);
    let target_layers = args.num_hidden_layers as usize;
    let layout = v4::state_layout(&args)?.slice(target_layers..target_layers + depth)?;
    let mut model = v4::V4Kernel::<Neural>::from_definition(args.clone(), definition, &context)?;
    super::reference::bind_parameters(model.static_modules_mut(), &context, |name, shape| {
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
            let values = super::fixtures::decode_gguf_tensor(&mut primary, physical)?;
            return Ok(NativeTensor::from_f32_slice(&values, shape, &context)?);
        }
        let recipe = draft
            .static_recipe(&args, name)
            .map_err(anyhow::Error::msg)?;
        super::backend::materialize_recipe(&recipe, draft.source().as_ref(), &context)
    })?;
    let mut units = (0..depth)
        .map(|local| {
            let mut unit = model.construct_unit(local + 1, 0, &context)?;
            super::reference::bind_parameters(&mut unit, &context, |name, _| {
                let recipe = draft
                    .unit_recipe(&args, local, name)
                    .map_err(anyhow::Error::msg)?;
                super::backend::materialize_recipe(&recipe, draft.source().as_ref(), &context)
            })?;
            Ok(unit)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut caches = PoolingAttentionState::<Neural, Cache>::device(layout)?;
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
    let anchor_id = u32::try_from(anchor.to_i32_vec(&context)?[0])?;
    let accepted = verify_target(&base, anchor_id, &proposals)?;
    if dspark {
        compare_dspark(
            &base.checkpoint,
            &args,
            model
                .static_modules_mut()
                .dspark
                .as_mut()
                .context("missing DSpark heads")?,
            &context,
        )?;
    } else {
        super::speculative::compare_embedded(&base.checkpoint, 1)?;
    }
    println!(
        "bound {} GGUF companion tensors, evaluated {} draft scores and checked a verification batch of {} proposals ({} accepted)",
        admitted.checkpoint().physical_tensor_count(),
        scores.len(),
        proposals.len(),
        accepted,
    );
    Ok(())
}

/// These two inputs come from separate invocations. The block produces all
/// residuals at once. Each readout then embeds its actual predecessor.
#[derive(Default)]
pub(super) struct Proposal {
    hidden: Vec<f32>,
    markov: Vec<f32>,
    pub(super) request: Option<serde_json::Value>,
}

#[cfg(feature = "tensor-capture")]
impl Proposal {
    const RESIDUAL: &'static str = "dspark.proposal.readout.residual";
    const MARKOV: &'static str = "dspark.proposal.markov.input";

    pub(super) fn plan() -> oi_kit_inference::api::SpeculativeActivationPlan {
        use oi_kit_inference::api::{
            SpeculativeActivationPlan, SPECULATIVE_ACTIVATION_SCHEMA_VERSION,
        };
        use oi_kit_inference_core::{capture::*, intervention::InterventionPlan};
        let usage = CaptureUsage {
            captures: 64,
            retained_bytes: 4 << 20,
            host_bytes: 4 << 20,
            encoded_bytes: 8 << 20,
        };
        SpeculativeActivationPlan {
            schema_version: SPECULATIVE_ACTIVATION_SCHEMA_VERSION,
            captures: CapturePlan {
                schema_version: CAPTURE_SCHEMA_VERSION,
                provenance: Default::default(),
                selections: [Self::RESIDUAL, Self::MARKOV]
                    .into_iter()
                    .map(|path| CaptureSelection {
                        id: path.into(),
                        path: path.into(),
                        schedule: Default::default(),
                        slices: vec![],
                        transform: CaptureTransform::FullTensor,
                    })
                    .collect(),
                limits: CaptureLimits {
                    per_step: usage,
                    cumulative: usage,
                    physical_native_bytes: None,
                    on_limit: CaptureLimitPolicy::Fail,
                },
            },
            interventions: InterventionPlan::none(),
            bounds: CaptureInvocationBounds {
                batch: 1,
                max_sequence: 32,
                max_context: None,
                max_predictions: 8,
            },
        }
    }

    pub(super) fn record(
        &mut self,
        capture: oi_kit_inference_core::speculative::SpeculativeActivationCapture,
    ) -> Result<()> {
        use oi_kit_inference_core::{
            capture::CapturePayload, speculative::SpeculativeActivationPhase as Phase,
            TensorObservationData,
        };
        for record in capture.captures.records {
            let Some(CapturePayload::Tensor(tensor)) = record.payload else {
                continue;
            };
            let TensorObservationData::F32(values) = tensor.data() else {
                anyhow::bail!("expected FP32 proposal activation")
            };
            match (record.path.as_str(), capture.phase) {
                (Self::RESIDUAL, Phase::FusedProposal) => {
                    ensure!(
                        self.hidden.is_empty() && matches!(tensor.shape(), [1, 4, _]),
                        "unexpected DSpark residual shape {:?}",
                        tensor.shape()
                    );
                    self.hidden.extend_from_slice(values);
                }
                (Self::MARKOV, Phase::FusedReadout { row }) => {
                    ensure!(
                        matches!(tensor.shape(), [1, 1, _])
                            && self.markov.len() == row * values.len(),
                        "invalid DSpark predecessor at {row}"
                    );
                    self.markov.extend_from_slice(values);
                }
                _ => anyhow::bail!(
                    "unexpected DSpark observation {} at {:?}",
                    record.path,
                    capture.phase
                ),
            }
        }
        Ok(())
    }
}

fn compare_dspark(
    checkpoint: &Path,
    args: &oi_kit_inference_architectures::deepseek::V4Args,
    heads: &mut oi_kit_inference_architectures::deepseek::v4::DsparkStatic<super::backend::Neural>,
    context: &super::backend::Context,
) -> Result<()> {
    use super::backend::NativeTensor;
    use oi_kit_inference_nn::Tensor;
    let mut proposal = Proposal::default();
    super::speculative::compare_dspark(checkpoint, &mut proposal)?;
    if crate::selected_ring_rank().is_some() {
        return Ok(());
    }
    let rank = args
        .dspark
        .as_ref()
        .context("missing DSpark configuration")?
        .markov_rank;
    let mut compare = |role: &str,
                       steps: i32,
                       hidden: &[f32],
                       markov: &[f32],
                       mut request: serde_json::Value|
     -> Result<()> {
        let hidden = NativeTensor::from_f32_slice(hidden, &[1, steps, args.hidden_size], context)?;
        let markov = NativeTensor::from_f32_slice(markov, &[1, steps, rank], context)?;
        let scores = heads.confidence(&hidden, &markov, context)?;
        request["measurement"] = "tensor".into();
        super::publisher_request(
            checkpoint,
            "deepseek_v4",
            role,
            &[scores.to_f32_vec(context)?],
            request,
        )
    };
    super::check("publisher_fp32", "confidence-live", || {
        let request = proposal.request.context("missing DSpark proposal replay")?;
        compare(
            "confidence-live",
            4,
            &proposal.hidden,
            &proposal.markov,
            request,
        )
    });
    // Retain the independent isolated head comparison on the original inputs.
    super::check("publisher_fp32", "confidence", || {
        let input = |width: i32, phase: f32| {
            (0..8 * width)
                .map(|i| libm::sinf(i as f32 * 0.13 + phase) + libm::cosf(i as f32 * 0.37 - phase))
                .collect::<Vec<_>>()
        };
        let hidden = input(args.hidden_size, 0.3);
        let markov = input(rank, 1.7);
        compare(
            "confidence",
            8,
            &hidden,
            &markov,
            serde_json::json!({"hidden":hidden,"markov":markov}),
        )
    });
    Ok(())
}

pub(super) fn safetensors_dspark(path: &Path) -> Result<()> {
    use super::backend::{self, Neural};
    use oi_kit_inference_architectures::{configuration::SafetensorsModelConfig, deepseek::v4};
    use oi_kit_inference_checkpoint::{
        recipe::DerivedWeightRecipe,
        store::{SafetensorsWeightStore, TensorSelection},
    };
    if crate::selected_ring_rank().is_some() {
        return super::speculative::compare_embedded(path, 4);
    }
    let artifact =
        oi_kit_inference::api::inspect_artifact(&oi_kit_inference::api::ArtifactSource::new(path))?;
    let (_, extension) = artifact
        .architecture_plan()
        .prediction_target_projection()?
        .context("missing DSpark prediction extension")?;
    let SafetensorsModelConfig::DeepSeekV4(args) = extension.model() else {
        anyhow::bail!("unexpected DSpark family")
    };
    let context = backend::open_context()?;
    let definition = v4::component_definition(args, None)?;
    let mut heads = v4::V4UnitFactory::from_definition(args.clone(), definition.into(), None)?
        .construct_dspark::<Neural>(&context)?
        .context("missing DSpark heads")?;
    let source = SafetensorsWeightStore::open(path)?;
    super::reference::bind_parameters(&mut heads, &context, |name, _| {
        // The publisher stores inverse block scales under .scale. MLX
        // exports the hyper-connection head as a nested module.
        let physical = if artifact.tensors().get(name).is_some() {
            name.to_owned()
        } else if let Some(module) = name.strip_suffix(".weight_scale_inv") {
            format!("{module}.scale")
        } else {
            name.replace(".hc_head_", ".hc_head.")
        };
        let recipe = DerivedWeightRecipe::source(physical, TensorSelection::Full);
        super::reference::component_parameter(recipe, &source, &context)
    })?;
    compare_dspark(path, args, &mut heads, &context)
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

fn deepseek_target_capture(
    checkpoint: &oi_kit_inference_gguf::Checkpoint,
    complete: &oi_kit_inference_architectures::deepseek::V4Args,
    context: &super::backend::Context,
) -> Result<(super::backend::NativeTensor, super::backend::NativeTensor)> {
    use super::backend::{Cache, NativeTensor, Neural};
    use oi_kit_inference_architectures::deepseek::{
        mtp::EmbeddedInput, translate_v4_gguf_weight_name, v4,
    };
    use oi_kit_inference_gguf::{Endian, GgmlType};
    use oi_kit_inference_nn::Tensor;
    use oi_kit_inference_runtime::{state::PoolingAttentionState, ResidentRuntime};
    use std::{collections::BTreeMap, sync::Arc};

    let args = complete.prediction_target()?;
    let definition = Arc::new(v4::component_definition(&args, None)?);
    let mut kernel = v4::V4Kernel::<Neural>::from_definition(args.clone(), definition, context)?;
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
                let gate = super::fixtures::decode_gguf_tensor(&mut source, physical("w1")?)?;
                let up = super::fixtures::decode_gguf_tensor(&mut source, physical("w3")?)?;
                let values = fuse_draft_experts(&gate, &up, &args);
                return Ok(NativeTensor::from_f32_slice(&values, shape, context)?);
            }
            ensure!(
                slot.starts_with("down_proj"),
                "unknown routed binding {name}"
            );
            let values = super::fixtures::decode_gguf_tensor(&mut source, physical("w2")?)?;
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
        let values = super::fixtures::decode_gguf_tensor(&mut source, physical)?;
        Ok(NativeTensor::from_f32_slice(&values, shape, context)?)
    };
    super::reference::bind_parameters(kernel.static_modules_mut(), context, &mut load)?;
    let mut model = ResidentRuntime::<_, Neural, PoolingAttentionState<Neural, Cache>>::new(
        kernel.into_model()?,
        context,
    )?;
    for unit in model.units_mut().iter_mut().flatten() {
        super::reference::bind_parameters(unit, context, &mut load)?;
    }
    let mut state = PoolingAttentionState::device(v4::state_layout(&args)?)?;
    let ids = NativeTensor::from_i32_slice(&TARGET_PROMPT, &[1, 5], context)?;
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
    Ok((anchor, capture))
}

fn verify_target(fixture: &super::Fixture, anchor: u32, proposals: &[u32]) -> Result<usize> {
    let tokens = std::iter::once(anchor)
        .chain(proposals.iter().copied())
        .map(i32::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    let vocabulary = fixture.vocabulary;
    let mut target = super::load(&fixture.checkpoint, fixture, true)?;
    let prefill_scores = super::prefill(&mut target, &TARGET_PROMPT)?;
    let prefill_row = super::row(&target, prefill_scores, vocabulary)?;
    ensure!(greedy_score(&prefill_row)? == anchor);
    let decode_row = |runtime: &mut super::Runtime, ids: &[i32]| {
        let tokens = super::backend::tokens(runtime, ids)?;
        let scores = super::backend::logits(runtime.decode(tokens)?.wait()?)
            .context("missing target decode scores")?;
        super::row(runtime, scores, vocabulary)
    };
    let sequential = tokens
        .iter()
        .map(|token| decode_row(&mut target, std::slice::from_ref(token)))
        .collect::<Result<Vec<_>>>()?;
    let mut target_choices = Vec::with_capacity(tokens.len());
    // Both sides use the facade's exact encoded target. Its decode API
    // publishes the last row, so replay each proposed prefix from the prompt.
    for (row, expected) in sequential.into_iter().enumerate() {
        target.reset()?;
        super::prefill(&mut target, &TARGET_PROMPT)?;
        let observed = decode_row(&mut target, &tokens[..=row])?;
        let choice = greedy_score(&expected)?;
        let report =
            super::compare_checkpoint_logit_rows(observed.clone(), expected, 1, vocabulary)?;
        ensure!(
            report.passed && greedy_score(&observed)? == choice,
            "verification row {row} differs from single-token decode: {report:?}",
        );
        target_choices.push(choice);
    }
    verify_draft(proposals, &target_choices)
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
