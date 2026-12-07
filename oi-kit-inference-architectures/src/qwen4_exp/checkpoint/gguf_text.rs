//! Text-weight contracts for llama.cpp 2145525a4081d66ff1a87cf43ef809f95a85ac0c, plus
//! the merged shared-input projections written by later converters.
//! Preparation is header-only; materialization is restricted to one owner/expert.
use super::recipes::ParameterScope;
use crate::qwen4_exp::{
    config::Config,
    prepared::PreparationError,
    target::declarations::{MixerParameters, TargetParameters, UnitParameters},
};
use oi_kit_inference_checkpoint::{
    gguf_store::GgufCatalog,
    recipe::{DerivedWeightRecipe as Recipe, RecipeDtype},
    schema::{
        CatalogPolicy, GgufCheckpointPlan, GgufTensorConstraint, GgufTypeConstraint,
        TensorOperation, TensorRole,
    },
    store::{
        PreparedCheckpointSource, PreparedTensorSource, SharedCheckpointSource, TensorSelection,
    },
    validation::{resolve_gguf_plan, ResolvedCheckpointPlan},
    LinearFormat,
};
use oi_kit_inference_gguf::{Checkpoint, GgmlType, QuantizedTensorRepresentation};
use oi_kit_inference_runtime::PreparedParameterRecipes;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

#[derive(Clone, Default)]
pub(in crate::qwen4_exp) struct Transform {
    pub(in crate::qwen4_exp) offset: bool,
    neg_log: bool,
    heads: Option<(usize, usize)>, // axis and unchanged prefix
    reshape: Option<Vec<usize>>,
}
#[derive(Clone)]
pub(in crate::qwen4_exp) struct Entry {
    pub(in crate::qwen4_exp) physical: String,
    pub(in crate::qwen4_exp) canonical: String,
    pub(in crate::qwen4_exp) shape: Vec<usize>,
    pub(in crate::qwen4_exp) scope: ParameterScope,
    pub(in crate::qwen4_exp) expert: bool,
    pub(in crate::qwen4_exp) transform: Transform,
    /// Output-row range inside a merged physical tensor.
    pub(in crate::qwen4_exp) rows: Option<(usize, usize)>,
    /// Input-column range inside a physical tensor that concatenates its
    /// members along the input; the range consists of whole encoded blocks.
    pub(in crate::qwen4_exp) columns: Option<(usize, usize)>,
}
impl Entry {
    pub(super) fn new(
        physical: impl Into<String>,
        canonical: impl Into<String>,
        shape: Vec<usize>,
        scope: ParameterScope,
    ) -> Self {
        Self {
            physical: physical.into(),
            canonical: canonical.into(),
            shape,
            scope,
            expert: false,
            transform: Transform::default(),
            rows: None,
            columns: None,
        }
    }
    pub(super) fn offset(mut self) -> Self {
        self.transform.offset = true;
        self
    }
    pub(super) fn with_columns(mut self, start: usize, end: usize) -> Self {
        self.columns = Some((start, end));
        self
    }
    fn heads(mut self, axis: usize, prefix: usize) -> Self {
        self.transform.heads = Some((axis, prefix));
        self
    }
    fn reshape(mut self, shape: Vec<usize>) -> Self {
        self.transform.reshape = Some(shape);
        self
    }
    fn neg_log(mut self) -> Self {
        self.transform.neg_log = true;
        self
    }
    fn expert(mut self) -> Self {
        self.expert = true;
        self
    }
    fn output(&self, original: &str) -> String {
        if original == self.physical {
            return self.canonical.clone();
        }
        let suffix = original
            .strip_prefix(
                self.physical
                    .strip_suffix(".weight")
                    .unwrap_or(&self.physical),
            )
            .expect("container companion prefix");
        if self.expert {
            format!("{}{}", self.canonical, suffix.replace('.', "_"))
        } else {
            format!(
                "{}{}",
                self.canonical
                    .strip_suffix(".weight")
                    .unwrap_or(&self.canonical),
                suffix
            )
        }
    }
}
/// One published split projection, referring to its fused logical slot.
pub(in crate::qwen4_exp) struct IndexerSourceProjection {
    pub(in crate::qwen4_exp) canonical: String,
    pub(in crate::qwen4_exp) logical: oi_kit_inference_nn::ParameterId,
    shape: Vec<usize>,
}
pub(in crate::qwen4_exp) fn indexer_sources(
    parameters: &crate::qwen4_exp::indexed::IndexedParameters,
) -> Result<[IndexerSourceProjection; 2], String> {
    use oi_kit_inference_nn::DeclareLogicalParameters;
    parameters.validate().map_err(|e| e.to_string())?;
    let declarations = parameters
        .index_projection
        .logical_parameters()
        .map_err(|e| e.to_string())?;
    let projection = &declarations[0];
    let root = projection
        .parameter
        .id
        .as_str()
        .strip_suffix("index_qk_proj.weight")
        .ok_or("GGUF indexer source does not reference the released fused identity")?;
    let geometry = parameters.index_geometry;
    Ok([
        ("index_q_proj", geometry.query_width() as usize),
        ("index_k_proj", geometry.key_width() as usize),
    ]
    .map(|(suffix, rows)| IndexerSourceProjection {
        canonical: format!("{root}{suffix}.weight"),
        logical: projection.parameter.id.clone(),
        shape: vec![rows, projection.shape[1]],
    }))
}
pub(in crate::qwen4_exp) fn prediction_block_entries(
    config: &Config,
    units: &[UnitParameters],
) -> Result<Vec<Entry>, String> {
    let mut parameters = super::schema::target_parameters(config)?;
    parameters.units = units.to_vec();
    Ok(entries(&parameters)?
        .into_iter()
        .filter(|e| matches!(e.scope, ParameterScope::Target(_)))
        .collect())
}

/// Keep native blocks in tiled order when grouping would split a block.
/// Converted weights and companions cannot supply raw blocks to a later
/// tensor rank. In that case select the dense representation before binding.
fn prepare_output_columns(
    parameters: &mut TargetParameters,
    checkpoint: &Checkpoint,
    decoded: &mut Vec<String>,
) -> Result<(), String> {
    for unit in &mut parameters.units {
        let UnitParameters::Decoder {
            layer,
            mixer: MixerParameters::Recurrent(sublayer),
            ..
        } = unit
        else {
            continue;
        };
        let name = format!("blk.{layer}.ssm_out.weight");
        let Some(tensor) = checkpoint.tensors().find(|t| t.descriptor().name == name) else {
            continue;
        };
        let (block, _) = tensor
            .descriptor()
            .ggml_type
            .block_and_bytes()
            .map_err(|e| e.to_string())?;
        let mixer = &mut sublayer.mixer;
        if crate::gated_delta::checkpoint::grouping_splits_block(mixer.geometry, block) {
            if tensor.is_encoded() {
                mixer.tiled_output_heads = true;
            } else if !tensor.is_decoded_f32() {
                decoded.push(name);
            }
        }
    }
    Ok(())
}

/// Recurrent output projections whose columns on this tensor rank do not start
/// and end on stored block boundaries. The rank reads them decoded to F32; every
/// other rank and placement keeps the packed tensor.
fn recurrent_output_shard_cuts(
    parameters: &TargetParameters,
    checkpoint: &Checkpoint,
    rank: oi_kit_inference_core::ParallelRankTopology,
) -> Result<Vec<String>, String> {
    let ranks = rank.tensor_parallel_size();
    if ranks <= 1 {
        return Ok(Vec::new());
    }
    let index = rank.tensor_parallel_rank();
    let mut cuts = Vec::new();
    for unit in &parameters.units {
        let UnitParameters::Decoder {
            layer,
            mixer: MixerParameters::Recurrent(sublayer),
            ..
        } = unit
        else {
            continue;
        };
        let name = format!("blk.{layer}.ssm_out.weight");
        let Some(tensor) = checkpoint.tensors().find(|t| t.descriptor().name == name) else {
            continue;
        };
        let (block, _) = tensor
            .descriptor()
            .ggml_type
            .block_and_bytes()
            .map_err(|e| e.to_string())?;
        if !tensor.is_encoded() {
            continue;
        }
        let cuts_block = sublayer.mixer.output_column_segments().any(|segment| {
            let width = segment.len() / ranks;
            let start = segment.start + index * width;
            !(start as u64).is_multiple_of(block) || !((start + width) as u64).is_multiple_of(block)
        });
        if cuts_block {
            cuts.push(name);
        }
    }
    Ok(cuts)
}
fn entries(parameters: &TargetParameters) -> Result<Vec<Entry>, String> {
    use oi_kit_inference_nn::DeclareLogicalParameters;
    parameters.logical_parameters().map_err(|e| e.to_string())?;
    let statics = &parameters.static_parameters;
    let mut e = Vec::new();
    for parameter in statics
        .embedding
        .logical_parameters()
        .map_err(|e| e.to_string())?
    {
        e.push(Entry::new(
            "token_embd.weight",
            parameter.parameter.id.to_string(),
            parameter.shape,
            ParameterScope::Static,
        ));
    }
    if let Some(head) = &statics.head {
        for parameter in head.logical_parameters().map_err(|e| e.to_string())? {
            e.push(Entry::new(
                "output.weight",
                parameter.parameter.id.to_string(),
                parameter.shape,
                ParameterScope::Static,
            ));
        }
    }
    residual_entries(
        &mut e,
        "output_hc",
        &statics.readout,
        ParameterScope::Static,
    )?;
    for unit in &parameters.units {
        let UnitParameters::Decoder {
            layer: l,
            mixer,
            feed_forward,
        } = unit
        else {
            continue;
        };
        let l = *l;
        let p = format!("blk.{l}");
        block_entries(&mut e, &p, mixer, feed_forward, ParameterScope::Target(l))?;
        if let Some(parameters) = parameters.units.iter().find_map(|unit| match unit {
            UnitParameters::Lexical { layer, parameters } if *layer == l => Some(parameters),
            _ => None,
        }) {
            let scope = ParameterScope::Lexical(l);
            for (physical, spec) in [
                ("ple_key", &parameters.key),
                ("ple_value", &parameters.value),
            ] {
                for parameter in spec.logical_parameters().map_err(|e| e.to_string())? {
                    e.push(Entry::new(
                        format!("{p}.{physical}.weight"),
                        parameter.parameter.id.as_str(),
                        parameter.shape,
                        scope,
                    ));
                }
            }
            for (physical, spec) in [
                ("norm_key", &parameters.key_norm),
                ("norm_query", &parameters.query_norm),
                ("norm_conv", &parameters.convolution_norm),
            ] {
                for parameter in spec.logical_parameters().map_err(|e| e.to_string())? {
                    e.push(
                        Entry::new(
                            format!("{p}.ple_{physical}.weight"),
                            parameter.parameter.id.as_str(),
                            parameter.shape,
                            scope,
                        )
                        .offset(),
                    );
                }
            }
            for parameter in parameters
                .convolution
                .logical_parameters()
                .map_err(|e| e.to_string())?
            {
                e.push(
                    Entry::new(
                        format!("{p}.ple_conv1d.weight"),
                        parameter.parameter.id.as_str(),
                        vec![parameter.shape[0], parameter.shape[2]],
                        scope,
                    )
                    .reshape(parameter.shape),
                );
            }
        }
    }
    Ok(e)
}

/// Normalization and projections of one gated residual mixer site.
pub(super) fn residual_entries(
    e: &mut Vec<Entry>,
    physical: &str,
    spec: &oi_kit_inference_nn::residual_streams::GatedResidualSpec,
    scope: ParameterScope,
) -> Result<(), String> {
    use oi_kit_inference_nn::DeclareLogicalParameters;
    for parameter in spec
        .normalization
        .logical_parameters()
        .map_err(|e| e.to_string())?
    {
        e.push(
            Entry::new(
                format!("{physical}_norm.weight"),
                parameter.parameter.id.to_string(),
                parameter.shape,
                scope,
            )
            .offset(),
        );
    }
    for (suffix, projection) in [("down", &spec.down), ("up", &spec.up)]
        .into_iter()
        .chain(spec.injection.as_ref().map(|p| ("inject", p)))
    {
        for parameter in projection.logical_parameters().map_err(|e| e.to_string())? {
            e.push(Entry::new(
                format!("{physical}_{suffix}.weight"),
                parameter.parameter.id.to_string(),
                parameter.shape,
                scope,
            ));
        }
    }
    Ok(())
}

/// Mixer, residual and feed-forward tensors of one decoder block stored
/// under the physical prefix `p` (`blk.N`).
pub(super) fn block_entries(
    e: &mut Vec<Entry>,
    p: &str,
    mixer: &MixerParameters,
    feed_forward: &crate::qwen4_exp::feed_forward::FeedForwardSublayerSpec,
    scope: ParameterScope,
) -> Result<(), String> {
    let mixer_residual = match mixer {
        MixerParameters::Recurrent(spec) => &spec.residual,
        MixerParameters::Indexed { residual, .. } => residual,
    };
    residual_entries(e, &format!("{p}.hc_attn"), mixer_residual, scope)?;
    residual_entries(e, &format!("{p}.hc_ffn"), &feed_forward.residual, scope)?;
    match mixer {
        MixerParameters::Recurrent(sublayer) => {
            let spec = &sublayer.mixer;
            let key_prefix = spec.geometry.qkv_ranges().map_err(|e| e.to_string())?[2].start;
            for (physical, projection, axis, prefix) in [
                ("attn_qkv", &spec.input_qkv, 0, key_prefix),
                ("attn_gate", &spec.input_gate, 0, 0),
                ("ssm_alpha", &spec.input_decay, 0, 0),
                ("ssm_beta", &spec.input_beta, 0, 0),
                ("ssm_out", &spec.output, 1, 0),
            ] {
                for parameter in projection.logical_parameters().map_err(|e| e.to_string())? {
                    let entry = Entry::new(
                        format!("{p}.{physical}.weight"),
                        parameter.parameter.id.to_string(),
                        parameter.shape,
                        scope,
                    );
                    e.push(if axis == 1 && spec.tiled_output_heads {
                        entry
                    } else {
                        entry.heads(axis, prefix)
                    });
                }
            }
            for parameter in spec
                .convolution
                .logical_parameters()
                .map_err(|e| e.to_string())?
            {
                e.push(
                    Entry::new(
                        format!("{p}.ssm_conv1d.weight"),
                        parameter.parameter.id.to_string(),
                        vec![parameter.shape[0], parameter.shape[2]],
                        scope,
                    )
                    .heads(0, key_prefix)
                    .reshape(parameter.shape),
                );
            }
            let declarations = spec.logical_parameters().map_err(|e| e.to_string())?;
            for (physical, parameter, heads, neg_log) in [
                ("ssm_dt.bias", &spec.decay_bias, true, false),
                ("ssm_a", &spec.transition, true, true),
                ("ssm_norm.weight", &spec.normalization_weight, false, false),
            ] {
                let declaration = declarations
                    .iter()
                    .find(|d| d.parameter.id == parameter.id)
                    .ok_or_else(|| format!("unresolved recurrent source slot {}", parameter.id))?;
                let mut entry = Entry::new(
                    format!("{p}.{physical}"),
                    parameter.id.to_string(),
                    declaration.shape.clone(),
                    scope,
                );
                if heads {
                    entry = entry.heads(0, 0);
                }
                if neg_log {
                    entry = entry.neg_log();
                }
                e.push(entry);
            }
        }
        MixerParameters::Indexed { parameters, .. } => {
            use oi_kit_inference_nn::{DeclareLogicalParameters, LogicalParameterRole};
            for (physical, projection) in ["attn_q", "attn_k", "attn_v", "attn_output"]
                .into_iter()
                .zip(parameters.projection.projections())
            {
                for parameter in projection.logical_parameters().map_err(|e| e.to_string())? {
                    if parameter.role == LogicalParameterRole::LinearWeight {
                        e.push(Entry::new(
                            format!("{p}.{physical}.weight"),
                            parameter.parameter.id.to_string(),
                            parameter.shape,
                            scope,
                        ));
                    }
                }
            }
            for (physical, source) in ["indexer.q_proj", "indexer.k_proj"]
                .into_iter()
                .zip(indexer_sources(parameters)?)
            {
                e.push(Entry::new(
                    format!("{p}.{physical}.weight"),
                    source.canonical,
                    source.shape,
                    scope,
                ));
            }
            for (physical, norm) in [
                ("attn_q_norm", &parameters.query_norm),
                ("attn_k_norm", &parameters.key_norm),
                ("indexer.q_norm", &parameters.index_query_norm),
                ("indexer.k_norm", &parameters.index_key_norm),
            ] {
                for parameter in norm.logical_parameters().map_err(|e| e.to_string())? {
                    e.push(
                        Entry::new(
                            format!("{p}.{physical}.weight"),
                            parameter.parameter.id.to_string(),
                            parameter.shape,
                            scope,
                        )
                        .offset(),
                    );
                }
            }
            for (physical, projection) in ["attn_q", "attn_k", "attn_v"]
                .into_iter()
                .zip(parameters.projection.projections())
            {
                for parameter in projection.logical_parameters().map_err(|e| e.to_string())? {
                    if parameter.role == LogicalParameterRole::LinearBias {
                        e.push(Entry::new(
                            format!("{p}.{physical}.bias"),
                            parameter.parameter.id.to_string(),
                            parameter.shape,
                            scope,
                        ));
                    }
                }
            }
        }
    }
    use oi_kit_inference_nn::DeclareLogicalParameters;
    let parameters = &feed_forward.feed_forward.parameters;
    for parameter in parameters
        .routed
        .selector
        .logical_parameters()
        .map_err(|e| e.to_string())?
    {
        e.push(Entry::new(
            format!("{p}.ffn_gate_inp.weight"),
            parameter.parameter.id.to_string(),
            parameter.shape,
            scope,
        ));
    }
    for (physical, projection) in [
        ("gate_inp_shexp", &parameters.shared_gate),
        ("gate_shexp", &parameters.shared.gate),
        ("up_shexp", &parameters.shared.up),
        ("down_shexp", &parameters.shared.down),
    ] {
        for parameter in projection.logical_parameters().map_err(|e| e.to_string())? {
            e.push(Entry::new(
                format!("{p}.ffn_{physical}.weight"),
                parameter.parameter.id.to_string(),
                parameter.shape,
                scope,
            ));
        }
    }
    for (physical, source) in ["gate", "up", "down"]
        .into_iter()
        .zip(super::experts::sources(
            &feed_forward.feed_forward.parameters.routed.experts,
            super::experts::SourceLayout::SplitBanks,
        )?)
    {
        e.push(
            Entry::new(
                format!("{p}.ffn_{physical}_exps.weight"),
                source.name,
                source.shape,
                scope,
            )
            .expert(),
        );
    }
    Ok(())
}
/// Projections that current llama.cpp converters publish as one tensor whose
/// output rows are the members' rows in this order.
const MERGED_ROWS: [(&str, [&str; 2]); 4] = [
    ("hc_attn_down_inject", ["hc_attn_down", "hc_attn_inject"]),
    ("hc_ffn_down_inject", ["hc_ffn_down", "hc_ffn_inject"]),
    ("attn_qkv_gate", ["attn_qkv", "attn_gate"]),
    ("ssm_beta_alpha", ["ssm_beta", "ssm_alpha"]),
];
/// Points member entries at a published merged tensor and its row range. A layer
/// must use either the merged tensor or all of its members, never both.
pub(in crate::qwen4_exp) fn use_merged_rows(
    entries: &mut [Entry],
    checkpoint: &Checkpoint,
) -> Result<(), String> {
    let descriptors: BTreeMap<&str, _> = checkpoint
        .tensors()
        .map(|t| (t.descriptor().name.as_str(), t.descriptor()))
        .collect();
    let present: BTreeSet<&str> = descriptors.keys().copied().collect();
    let layers: BTreeSet<String> = entries
        .iter()
        .filter_map(|e| {
            let rest = e.physical.strip_prefix("blk.")?;
            Some(format!("blk.{}", rest.split_once('.')?.0))
        })
        .collect();
    for layer in layers {
        for (merged, members) in MERGED_ROWS {
            let merged = format!("{layer}.{merged}.weight");
            let Some(descriptor) = descriptors.get(merged.as_str()) else {
                continue;
            };
            // Members read whole encoded rows, so each row must consist of
            // complete native blocks.
            let (block, _) = descriptor
                .ggml_type
                .block_and_bytes()
                .map_err(|e| e.to_string())?;
            if !descriptor
                .dimensions
                .first()
                .is_some_and(|width| width.is_multiple_of(block))
            {
                return Err(format!(
                    "{merged} rows are not whole {block}-value GGUF blocks"
                ));
            }
            let mut start = 0;
            for member in members {
                let physical = format!("{layer}.{member}.weight");
                if present.contains(physical.as_str()) {
                    return Err(format!("GGUF contains both {merged} and {physical}"));
                }
                let entry = entries
                    .iter_mut()
                    .find(|e| e.physical == physical && e.shape.len() == 2)
                    .ok_or_else(|| format!("{merged} has no declared {member} projection"))?;
                entry.physical = merged.clone();
                entry.rows = Some((start, start + entry.shape[0]));
                start += entry.shape[0];
            }
        }
    }
    Ok(())
}
/// Metadata-only text layout, representation and recipe authority. Binding consumes
/// an existing exact source; this plan never opens a store or reads tensor payloads.
#[derive(Clone)]
pub struct GgufTextPlan {
    pub(in crate::qwen4_exp) parameters: Arc<TargetParameters>,
    config: Config,
    pub(in crate::qwen4_exp) table: super::GgufTableSourcePlan,
    checkpoint: Checkpoint,
    admitted: Checkpoint,
    checkpoint_plan: GgufCheckpointPlan,
    mapping: Vec<oi_kit_inference_gguf::TranslatedTensorLayout>,
    resolution: ResolvedCheckpointPlan,
    catalog: GgufCatalog,
    entries: Vec<Entry>,
    expert_scales: BTreeMap<String, String>,
    pub(in crate::qwen4_exp) formats: BTreeMap<String, LinearFormat>,
}
impl GgufTextPlan {
    /// Parses released text metadata and validates every ordinary/expert descriptor.
    /// The table shares this source and is exposed only through restricted row owners.
    pub fn prepare(checkpoint: &Checkpoint) -> Result<Self, PreparationError> {
        let config =
            Config::from_gguf(checkpoint).map_err(|e| PreparationError::Contract(e.to_string()))?;
        Self::with_config(checkpoint, config, Vec::new())
    }
    /// The same header prepared for one tensor rank whose column ranges cut stored
    /// recurrent output blocks: those projections are decoded to F32 for this rank.
    /// `None` when the rank keeps every admitted representation.
    pub(crate) fn for_tensor_rank(
        &self,
        rank: oi_kit_inference_core::ParallelRankTopology,
    ) -> Result<Option<Self>, PreparationError> {
        let cuts = recurrent_output_shard_cuts(&self.parameters, &self.checkpoint, rank)
            .map_err(PreparationError::Contract)?;
        if cuts.is_empty() {
            return Ok(None);
        }
        Self::with_config(&self.admitted, self.config.clone(), cuts).map(Some)
    }
    fn with_config(
        checkpoint: &Checkpoint,
        config: Config,
        mut decoded: Vec<String>,
    ) -> Result<Self, PreparationError> {
        let fail = |e: String| PreparationError::Contract(e);
        let admitted = checkpoint.clone();
        let table = super::GgufTableSourcePlan::prepare(checkpoint, &config)?;
        let checkpoint = table.checkpoint();
        // Reject oversized geometry before forming projection dimensions. Header
        // integers may each fit i32 while their architectural products do not.
        let a = &config.attention;
        let r = &config.recurrent;
        let products = [
            a.heads
                .checked_mul(a.head_dim)
                .and_then(|v| v.checked_mul(2)),
            a.kv_heads.checked_mul(a.head_dim),
            a.index_heads.checked_mul(a.index_head_dim),
            a.index_kv_heads.checked_mul(a.index_head_dim),
            oi_kit_inference_nn::GatedDeltaHeadGeometry::new(
                r.key_heads,
                r.value_heads,
                r.key_dim,
                r.value_dim,
            )
            .and_then(|geometry| geometry.qkv_width())
            .ok(),
            config.experts.intermediate.checked_mul(2),
        ];
        if products.iter().any(Option::is_none) {
            return Err(fail("GGUF projection geometry exceeds i32".into()));
        }
        let mut parameters = super::schema::target_parameters(&config).map_err(fail)?;
        prepare_output_columns(&mut parameters, checkpoint, &mut decoded).map_err(fail)?;
        let parameters = Arc::new(parameters);
        let mut entries = entries(&parameters).map_err(fail)?;
        use_merged_rows(&mut entries, checkpoint).map_err(fail)?;
        squeeze_shared_gates(&mut entries, checkpoint);
        let mut expert_scales = BTreeMap::new();
        let mut scaled_constraints = Vec::new();
        for entry in entries.iter().filter(|entry| entry.expert) {
            let Some(prefix) = entry.physical.strip_suffix(".weight") else {
                continue;
            };
            let scale = format!("{prefix}.scale");
            let input_scale = format!("{prefix}.input_scale");
            let has_tensor = |key: &str| {
                checkpoint
                    .tensors()
                    .any(|tensor| tensor.descriptor().name == key)
            };
            if has_tensor(scale.as_str()) {
                let is_nvfp4 = checkpoint.tensors().any(|tensor| {
                    tensor.descriptor().name == entry.physical
                        && tensor.descriptor().ggml_type == GgmlType::NvFp4
                });
                if !is_nvfp4 {
                    return Err(fail(format!("{scale} requires an NVFP4 expert bank")));
                }
                decoded.push(entry.physical.clone());
                let mut constraint = GgufTensorConstraint::required(
                    &scale,
                    [entry.shape[0]],
                    GgufTypeConstraint::Exact(GgmlType::F32),
                );
                constraint.role = TensorRole::RecipeInput;
                scaled_constraints.push(constraint);
                expert_scales.insert(entry.canonical.clone(), scale);
            }
            if has_tensor(input_scale.as_str()) {
                // Dense F32 execution consumes weight scales; activation scales
                // belong to native A4 execution over the original packed bank.
                let mut constraint = GgufTensorConstraint::required(
                    &input_scale,
                    [entry.shape[0]],
                    GgufTypeConstraint::Exact(GgmlType::F32),
                );
                constraint.role = TensorRole::ArtifactMetadata;
                scaled_constraints.push(constraint);
            }
        }
        decoded.extend(mixed_pairs(
            checkpoint,
            parameters.units.iter().filter_map(|unit| match unit {
                UnitParameters::Decoder { layer, .. } => Some(format!("blk.{layer}")),
                _ => None,
            }),
        )?);
        let checkpoint = checkpoint
            .clone()
            .into_tensor_representation(decoded, QuantizedTensorRepresentation::DecodedF32)
            .map_err(|e| fail(e.to_string()))?;
        let mut constraints = entry_constraints(&entries)?;
        constraints.push(table.constraint().clone());
        constraints.extend(table.scale_constraint());
        constraints.extend(scaled_constraints);
        // All owners share one physical source; each binding projects its exact keys.
        let plan = GgufCheckpointPlan::new(
            "qwen4_exp target weights",
            constraints,
            vec![],
            CatalogPolicy::non_strict(),
        )
        .map_err(|e| fail(e.to_string()))?;
        let (mapped, mut formats) = entry_outputs(&entries, &checkpoint)?;
        let mapping = checkpoint
            .translated_outputs(|name| mapped.get(name).cloned().unwrap_or_else(|| name.into()))
            .map_err(|e| fail(e.to_string()))?;
        let resolution = resolve_gguf_plan(&checkpoint, &plan)
            .map_err(|e| fail(format!("GGUF text contract did not resolve: {e:?}")))?;
        let catalog = GgufCatalog::from_resolved_checkpoint(&checkpoint, &resolution, &mapping)?;
        link_formats(&mut formats, &parameters.units)?;
        if parameters.static_parameters.head.is_none() {
            let statics = &parameters.static_parameters;
            let output = statics.output_projection();
            formats.insert("lm_head.weight".into(), formats[output.weight.id.as_str()]);
        }
        let this = Self {
            parameters,
            config,
            table,
            checkpoint,
            admitted,
            checkpoint_plan: plan,
            mapping,
            resolution,
            catalog,
            entries,
            expert_scales,
            formats,
        };
        // Validate transformed shape/dtype contracts now without reading payloads.
        this.parameter_recipes(ParameterScope::Static)?;
        for unit in &this.parameters.units {
            match unit {
                UnitParameters::Decoder { layer, .. } => {
                    this.parameter_recipes(ParameterScope::Target(*layer))?;
                    this.expert_recipes(*layer, 0)?;
                }
                UnitParameters::Lexical { layer, .. } => {
                    this.parameter_recipes(ParameterScope::Lexical(*layer))?;
                }
            }
        }
        Ok(this)
    }

    /// Retained checkpoint after table and projection representation selection.
    pub fn checkpoint(&self) -> &Checkpoint {
        &self.checkpoint
    }
    /// Architecture constraints resolved against the selected representations.
    pub fn checkpoint_plan(&self) -> &GgufCheckpointPlan {
        &self.checkpoint_plan
    }
    /// Exact canonical mapping for the ordinary source factory.
    pub fn mapping(&self) -> &[oi_kit_inference_gguf::TranslatedTensorLayout] {
        &self.mapping
    }
    /// Retained selected physical source set.
    pub fn resolution(&self) -> &ResolvedCheckpointPlan {
        &self.resolution
    }
    /// Shared canonical metadata projection, without readable source methods.
    pub fn catalog(&self) -> &GgufCatalog {
        &self.catalog
    }
    /// Checks every retained output before binding; never reopens the checkpoint.
    pub fn bind(self, source: SharedCheckpointSource) -> Result<GgufTextWeights, PreparationError> {
        let keys: BTreeSet<_> = self.catalog.keys().into_iter().collect();
        if source.source_keys().into_iter().collect::<BTreeSet<_>>() != keys {
            return Err(PreparationError::Contract(
                "GGUF source set differs from admitted text outputs".into(),
            ));
        }
        let expected = keys
            .into_iter()
            .map(|key| {
                let entry = PreparedTensorSource {
                    metadata: self.catalog.metadata(&key)?,
                    provenance: self.catalog.source_provenance(&key)?,
                };
                Ok((key, entry))
            })
            .collect::<Result<BTreeMap<_, _>, oi_kit_inference_checkpoint::store::StoreError>>()?;
        let source: SharedCheckpointSource =
            Arc::new(PreparedCheckpointSource::new(source, expected)?);
        Ok(GgufTextWeights { plan: self, source })
    }
    fn validate_recipes(
        &self,
        recipes: BTreeMap<String, Recipe>,
    ) -> Result<BTreeMap<String, Recipe>, PreparationError> {
        for recipe in recipes.values() {
            recipe
                .infer(&self.catalog)
                .map_err(|e| PreparationError::Contract(e.to_string()))?;
        }
        Ok(recipes)
    }
    /// Text configuration normalized from the same retained artifact.
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub(crate) fn parameter_declaration(&self) -> &TargetParameters {
        &self.parameters
    }
    /// Actual selected format, including F32 views of differently encoded pairs
    /// and of recurrent output projections whose blocks a tensor rank cuts.
    pub fn format(&self, name: &str) -> Option<LinearFormat> {
        self.formats.get(name).copied()
    }
    /// One ordinary layer, lexical injection or static source owner.
    pub fn parameter_recipes(
        &self,
        scope: ParameterScope,
    ) -> Result<BTreeMap<String, Recipe>, PreparationError> {
        let fail = |e: String| PreparationError::Contract(e);
        if matches!(scope, ParameterScope::Prediction(_)) {
            return Err(PreparationError::MissingPrediction);
        }
        if !self.entries.iter().any(|e| e.scope == scope) {
            return Err(fail(
                "GGUF text artifact does not contain this parameter scope".into(),
            ));
        }
        let mut result = role_recipes(&self.entries, &self.catalog, scope, |scope| {
            self.recurrent_geometry(scope)
        })?;
        if let ParameterScope::Target(l) = scope {
            if let Some((MixerParameters::Indexed { parameters, .. }, _)) =
                self.parameters.decoder(l)
            {
                concat_indexer(&mut result, parameters, &self.catalog)?;
            }
        }
        if scope == ParameterScope::Static && self.parameters.static_parameters.head.is_none() {
            let statics = &self.parameters.static_parameters;
            let output = statics.output_projection();
            let prefix = output
                .weight
                .id
                .as_str()
                .strip_suffix(".weight")
                .expect("declared vocabulary weight");
            for suffix in ["weight", "scales", "biases"] {
                if let Some(r) = result.get(&format!("{prefix}.{suffix}")).cloned() {
                    result.insert(format!("lm_head.{suffix}"), r);
                }
            }
        }
        self.validate_recipes(result)
    }
    fn recurrent_geometry(
        &self,
        scope: ParameterScope,
    ) -> Result<oi_kit_inference_nn::GatedDeltaHeadGeometry, PreparationError> {
        if let ParameterScope::Target(layer) = scope {
            if let Some((MixerParameters::Recurrent(spec), _)) = self.parameters.decoder(layer) {
                return Ok(spec.mixer.geometry);
            }
        }
        Err(PreparationError::Contract(
            "recurrent transform has no declared recurrent owner".into(),
        ))
    }

    /// One expert selection, including every scale/bias companion; no full bank read.
    pub fn expert_recipes(
        &self,
        layer: usize,
        expert: usize,
    ) -> Result<BTreeMap<String, Recipe>, PreparationError> {
        let (_, feed_forward) = self
            .parameters
            .decoder(layer)
            .ok_or_else(|| PreparationError::Contract("expert layer is outside target".into()))?;
        if expert
            >= feed_forward
                .feed_forward
                .parameters
                .routed
                .experts
                .group_count() as usize
        {
            return Err(PreparationError::Contract(
                "expert is outside the declared routed unit".into(),
            ));
        }
        let bank = self.expert_bank_recipes(layer)?;
        let selection = TensorSelection::Range {
            axis: 0,
            start: expert,
            end: expert + 1,
        };
        let recipes = bank
            .iter()
            .map(|(name, recipe)| {
                oi_kit_inference_runtime::select_parameter_recipe(
                    &self.catalog,
                    name,
                    recipe,
                    Some(std::slice::from_ref(&selection)),
                )
                .map(|recipe| (name.clone(), recipe))
                .map_err(PreparationError::from)
            })
            .collect::<Result<_, _>>()?;
        self.validate_recipes(recipes)
    }
    pub(in crate::qwen4_exp) fn expert_bank_recipes(
        &self,
        layer: usize,
    ) -> Result<BTreeMap<String, Recipe>, PreparationError> {
        let (_, feed_forward) = self
            .parameters
            .decoder(layer)
            .ok_or_else(|| PreparationError::Contract("expert layer is outside target".into()))?;
        scaled_bank_recipes(
            &self.catalog,
            &feed_forward.feed_forward.parameters.routed.experts,
            &self.expert_scales,
        )
    }
}

/// Recipes of every non-expert entry of `scope`: the source tensor (or the
/// member rows or columns of a merged one) with its companions and the
/// declared transforms.
pub(super) fn role_recipes(
    entries: &[Entry],
    catalog: &GgufCatalog,
    scope: ParameterScope,
    recurrent_geometry: impl Fn(
        ParameterScope,
    )
        -> Result<oi_kit_inference_nn::GatedDeltaHeadGeometry, PreparationError>,
) -> Result<BTreeMap<String, Recipe>, PreparationError> {
    let fail = |e: String| PreparationError::Contract(e);
    let mut result = BTreeMap::new();
    for e in entries.iter().filter(|e| e.scope == scope && !e.expert) {
        let source = if e.rows.is_some() || e.columns.is_some() {
            &e.physical
        } else {
            &e.canonical
        };
        let source_prefix = source.strip_suffix(".weight").unwrap_or(source);
        let target_prefix = e.canonical.strip_suffix(".weight").unwrap_or(&e.canonical);
        let keys = catalog.keys();
        for key in keys.into_iter().filter(|k| {
            k == source
                || (source.ends_with(".weight")
                    && (*k == format!("{source_prefix}.scales")
                        || *k == format!("{source_prefix}.biases")))
        }) {
            let mut shape = catalog.metadata(&key)?.logical_shape;
            // Member rows are read directly from the merged source, together
            // with the same rows of any scale or bias companion. Member
            // columns are whole encoded blocks or quantization groups of each
            // row, in the source and in each companion.
            let selection = match (e.rows, e.columns) {
                (Some((start, end)), _) => {
                    shape[0] = end - start;
                    TensorSelection::Range {
                        axis: 0,
                        start,
                        end,
                    }
                }
                (None, Some((start, end))) => {
                    // Native block encodings expose their rows in encoded
                    // units and affine encodings in packed words or groups,
                    // so the input range is scaled to this key's own width.
                    let width = entries
                        .iter()
                        .filter(|other| other.physical == e.physical)
                        .filter_map(|other| other.columns.map(|(_, end)| end))
                        .max()
                        .unwrap_or(end);
                    let units = shape[1];
                    if (start * units) % width != 0 || (end * units) % width != 0 {
                        return Err(fail(format!(
                            "{key} input columns {start}..{end} are not whole encoded blocks or groups"
                        )));
                    }
                    let (start, end) = (start * units / width, end * units / width);
                    shape[1] = end - start;
                    TensorSelection::Range {
                        axis: 1,
                        start,
                        end,
                    }
                }
                (None, None) => TensorSelection::Full,
            };
            let mut recipe = Recipe::source(&key, selection);
            let target = if key == *source {
                e.canonical.clone()
            } else {
                format!("{target_prefix}{}", &key[source_prefix.len()..])
            };
            if e.transform.neg_log {
                recipe = Recipe::NegLog {
                    input: Box::new(recipe),
                };
            }
            if e.transform.offset {
                recipe = Recipe::SubtractOne {
                    input: Box::new(recipe),
                };
            }
            if let Some((axis, prefix)) = e.transform.heads {
                recipe = crate::gated_delta::checkpoint::grouped_value_heads(
                    recipe,
                    &shape,
                    axis,
                    prefix,
                    recurrent_geometry(scope)?.key_heads() as usize,
                    recurrent_geometry(scope)?.value_heads() as usize,
                )
                .map_err(fail)?;
            }
            if let Some(shape) = &e.transform.reshape {
                recipe = Recipe::Reshape {
                    input: Box::new(recipe),
                    shape: shape.clone(),
                };
            }
            result.insert(target, recipe);
        }
    }
    Ok(result)
}

/// Replaces the published query and key projections of an indexer by the
/// family's fused projection, with each companion concatenated alike.
pub(super) fn concat_indexer(
    result: &mut BTreeMap<String, Recipe>,
    parameters: &crate::qwen4_exp::indexed::IndexedParameters,
    catalog: &GgufCatalog,
) -> Result<(), PreparationError> {
    let fail = |e: String| PreparationError::Contract(e);
    let [query, key] = indexer_sources(parameters).map_err(fail)?;
    let companion = |weight: &str, suffix: &str| {
        format!(
            "{}.{}",
            weight
                .strip_suffix(".weight")
                .expect("declared indexer weight"),
            suffix
        )
    };
    for suffix in ["weight", "scales", "biases"] {
        let q = companion(&query.canonical, suffix);
        let k = companion(&key.canonical, suffix);
        if let Some(q) = result.remove(&q) {
            let k = result
                .remove(&k)
                .ok_or_else(|| fail("incomplete indexer companion pair".into()))?;
            result.insert(
                companion(query.logical.as_str(), suffix),
                Recipe::Concatenate {
                    axis: 0,
                    inputs: uniform_inputs(catalog, vec![q, k])?,
                },
            );
        }
    }
    Ok(())
}

/// Concatenated inputs share one storage type; differing floating types are
/// widened to F32.
pub(super) fn uniform_inputs(
    catalog: &GgufCatalog,
    inputs: Vec<Recipe>,
) -> Result<Vec<Recipe>, PreparationError> {
    let dtypes = inputs
        .iter()
        .map(|r| {
            r.infer(catalog)
                .map(|m| m.dtype)
                .map_err(|e| PreparationError::Contract(e.to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if dtypes.windows(2).all(|d| d[0] == d[1]) {
        return Ok(inputs);
    }
    if !dtypes
        .iter()
        .all(|d| matches!(d, RecipeDtype::F16 | RecipeDtype::BF16 | RecipeDtype::F32))
    {
        return Err(PreparationError::Contract(
            "incompatible concatenated GGUF storage types".into(),
        ));
    }
    Ok(inputs
        .into_iter()
        .map(|input| Recipe::Cast {
            input: Box::new(input),
            dtype: RecipeDtype::F32,
        })
        .collect())
}

/// Recipes of a complete split expert bank, keyed by their binding targets.
pub(super) fn bank_recipes(
    catalog: &GgufCatalog,
    experts: &oi_kit_inference_nn::GroupedGatedProductSpec,
) -> Result<BTreeMap<String, Recipe>, PreparationError> {
    scaled_bank_recipes(catalog, experts, &BTreeMap::new())
}

fn scaled_bank_recipes(
    catalog: &GgufCatalog,
    experts: &oi_kit_inference_nn::GroupedGatedProductSpec,
    scales: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, Recipe>, PreparationError> {
    let apply_scale = |recipe: Recipe| {
        if let Recipe::Source { key, .. } = &recipe {
            if let Some(scale) = scales.get(key) {
                return Recipe::ScaleF32 {
                    weight: Box::new(recipe),
                    scale: Box::new(Recipe::source(scale, TensorSelection::Full)),
                };
            }
        }
        recipe
    };
    let source = experts.packed_parameters()?;
    let root = super::experts::source_root(&source).map_err(PreparationError::Contract)?;
    let mut recipes = crate::shared_routed::checkpoint::gated_expert_recipes(
        catalog,
        root,
        0..source.group_count(),
        TensorSelection::Full,
        super::schema::aliases,
    )
    .map_err(PreparationError::Contract)?;
    for recipe in recipes.values_mut() {
        if let Recipe::Concatenate { inputs, .. } = recipe {
            *inputs = uniform_inputs(
                catalog,
                std::mem::take(inputs)
                    .into_iter()
                    .map(apply_scale)
                    .collect(),
            )?;
        } else {
            *recipe = apply_scale(recipe.clone());
        }
    }
    let recipes = recipes
        .into_iter()
        .map(|(name, recipe)| {
            super::experts::binding_target(&source, &name).map(|target| (target, recipe))
        })
        .collect::<Result<BTreeMap<_, _>, _>>()
        .map_err(PreparationError::Contract)?;
    for recipe in recipes.values() {
        recipe
            .infer(catalog)
            .map_err(|e| PreparationError::Contract(e.to_string()))?;
    }
    Ok(recipes)
}

/// Accepts the published `[1, h]` shared-expert gate as its squeezed vector.
pub(super) fn squeeze_shared_gates(entries: &mut [Entry], checkpoint: &Checkpoint) {
    for entry in entries.iter_mut() {
        if entry.canonical.ends_with(".shared_expert_gate.weight")
            && checkpoint.tensors().any(|t| {
                t.descriptor().name == entry.physical
                    && t.descriptor().row_major_shape() == [entry.shape[1] as u64]
            })
        {
            entry.transform.reshape = Some(entry.shape.clone());
            entry.shape.remove(0);
        }
    }
}

/// Tensors of concatenated Q/K and gate/up pairs that must be decoded to F32
/// because the members of a pair differ in encoding. Whole-block pairs keep
/// their encoding; a full bank is never read.
pub(super) fn mixed_pairs(
    checkpoint: &Checkpoint,
    blocks: impl IntoIterator<Item = String>,
) -> Result<Vec<String>, PreparationError> {
    let fail = |e: String| PreparationError::Contract(e);
    let mut decoded = Vec::new();
    for p in blocks {
        for pair in [
            [
                format!("{p}.indexer.q_proj.weight"),
                format!("{p}.indexer.k_proj.weight"),
            ],
            [
                format!("{p}.ffn_gate_exps.weight"),
                format!("{p}.ffn_up_exps.weight"),
            ],
        ] {
            let ts: Vec<_> = pair
                .iter()
                .filter_map(|name| {
                    checkpoint.shards().iter().find_map(|s| {
                        s.tensors()
                            .iter()
                            .find(|t| t.descriptor().name == *name)
                            .map(|t| (s, t))
                    })
                })
                .collect();
            if ts.len() == 2
                && (crate::linear_format::gguf_tensor_format(ts[0].1, ts[0].0.endian())
                    != crate::linear_format::gguf_tensor_format(ts[1].1, ts[1].0.endian())
                    || ts[0].1.outputs()[0].dtype != ts[1].1.outputs()[0].dtype)
            {
                for (_, t) in ts {
                    if t.descriptor()
                        .ggml_type
                        .block_and_bytes()
                        .map_err(|e| fail(e.to_string()))?
                        .0
                        > 1
                    {
                        decoded.push(t.descriptor().name.clone());
                    }
                }
            }
        }
    }
    Ok(decoded)
}

/// Header constraints of every entry; a merged tensor is constrained once
/// with the combined member rows or columns.
pub(super) fn entry_constraints(
    entries: &[Entry],
) -> Result<Vec<GgufTensorConstraint>, PreparationError> {
    let fail = |e: String| PreparationError::Contract(e);
    let mut merged_shapes = BTreeMap::<&str, Vec<usize>>::new();
    for e in entries {
        if let Some((_, end)) = e.rows {
            let shape = merged_shapes
                .entry(&e.physical)
                .or_insert_with(|| vec![0, e.shape[1]]);
            if shape[1] != e.shape[1] {
                return Err(fail(format!(
                    "{} members have different input widths",
                    e.physical
                )));
            }
            shape[0] = shape[0].max(end);
        }
        if let Some((_, end)) = e.columns {
            let shape = merged_shapes
                .entry(&e.physical)
                .or_insert_with(|| vec![e.shape[0], 0]);
            if shape[0] != e.shape[0] {
                return Err(fail(format!(
                    "{} members have different output widths",
                    e.physical
                )));
            }
            shape[1] = shape[1].max(end);
        }
    }
    let mut constraints: Vec<_> = entries
        .iter()
        .filter(|e| e.rows.is_none() && e.columns.is_none())
        .map(|e| {
            GgufTensorConstraint::required(
                &e.physical,
                e.shape.clone(),
                GgufTypeConstraint::OperationClass(
                    if e.shape.len() == 1 || e.transform.reshape.is_some() {
                        TensorOperation::Dense
                    } else {
                        TensorOperation::Matrix
                    },
                ),
            )
        })
        .collect();
    constraints.extend(merged_shapes.into_iter().map(|(physical, shape)| {
        GgufTensorConstraint::required(
            physical,
            shape,
            GgufTypeConstraint::OperationClass(TensorOperation::Matrix),
        )
    }));
    Ok(constraints)
}

/// Canonical output names of every entry read whole, and the selected format
/// of every entry present in the checkpoint. Merged tensors keep their
/// physical keys; recipes select their members.
pub(super) fn entry_outputs(
    entries: &[Entry],
    checkpoint: &Checkpoint,
) -> Result<(BTreeMap<String, String>, BTreeMap<String, LinearFormat>), PreparationError> {
    let fail = |e: String| PreparationError::Contract(e);
    let mut mapped = BTreeMap::new();
    let mut formats = BTreeMap::new();
    for entry in entries {
        if let Some((shard, tensor)) = checkpoint.shards().iter().find_map(|s| {
            s.tensors()
                .iter()
                .find(|t| t.descriptor().name == entry.physical)
                .map(|t| (s, t))
        }) {
            formats.insert(
                entry.canonical.clone(),
                crate::linear_format::gguf_tensor_format(tensor, shard.endian()).map_err(fail)?,
            );
            // Merged tensors keep their physical keys; recipes select members.
            if entry.rows.is_none() && entry.columns.is_none() {
                for output in tensor.outputs() {
                    mapped.insert(output.name.clone(), entry.output(&output.name));
                }
            }
        }
    }
    Ok((mapped, formats))
}

/// Gives fused logical parameters (the gate/up bank, the indexer Q/K
/// projection) the format of their first published member.
pub(super) fn link_formats(
    formats: &mut BTreeMap<String, LinearFormat>,
    units: &[UnitParameters],
) -> Result<(), PreparationError> {
    let fail = |e: String| PreparationError::Contract(e);
    for unit in units {
        let UnitParameters::Decoder {
            mixer,
            feed_forward,
            ..
        } = unit
        else {
            continue;
        };
        let mut sources = super::experts::sources(
            &feed_forward.feed_forward.parameters.routed.experts,
            super::experts::SourceLayout::SplitBanks,
        )
        .map_err(fail)?;
        let gate = sources.remove(0);
        let mut links = vec![(gate.logical.to_string(), gate.name)];
        if let MixerParameters::Indexed { parameters, .. } = mixer {
            let [query, _] = indexer_sources(parameters).map_err(fail)?;
            links.push((query.logical.to_string(), query.canonical));
        }
        for (target, member) in links {
            if let Some(&format) = formats.get(&member) {
                formats.insert(target, format);
            }
        }
    }
    Ok(())
}

/// Exact text recipes bound to the source checked by its header plan.
#[derive(Clone)]
pub struct GgufTextWeights {
    pub(in crate::qwen4_exp) plan: GgufTextPlan,
    pub(in crate::qwen4_exp) source: SharedCheckpointSource,
}
impl GgufTextWeights {
    /// Retained source-free representation and recipe authority.
    pub fn plan(&self) -> &GgufTextPlan {
        &self.plan
    }
    /// Exact bound source; no subsequent artifact discovery is needed.
    pub fn source(&self) -> &SharedCheckpointSource {
        &self.source
    }
    /// Normalized text geometry.
    pub fn config(&self) -> &Config {
        self.plan.config()
    }
    /// Selected executable encoding for a canonical parameter.
    pub fn format(&self, name: &str) -> Option<LinearFormat> {
        self.plan.format(name)
    }
    /// Restricted static, decoder or lexical parameter owner.
    pub fn parameters(
        &self,
        scope: ParameterScope,
    ) -> Result<PreparedParameterRecipes, PreparationError> {
        PreparedParameterRecipes::new(
            "qwen4_exp prepared owner",
            self.source.clone(),
            self.plan.parameter_recipes(scope)?,
        )
        .map_err(PreparationError::from)
    }
    /// One bounded expert selection with all exact companions.
    pub fn expert(
        &self,
        layer: usize,
        expert: usize,
    ) -> Result<PreparedParameterRecipes, PreparationError> {
        PreparedParameterRecipes::new(
            "qwen4_exp prepared owner",
            self.source.clone(),
            self.plan.expert_recipes(layer, expert)?,
        )
        .map_err(PreparationError::from)
    }
}
