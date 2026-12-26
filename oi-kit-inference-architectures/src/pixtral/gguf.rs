//! Content-backed admission of the published Pixtral/projector companion.

use oi_kit_inference_checkpoint::schema::{
    CatalogPolicy, GgufCheckpointPlan, GgufTensorConstraint, GgufTypeConstraint, TensorRole,
};
use oi_kit_inference_gguf::{Checkpoint, GgmlType, MetadataValue};

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("{0}")]
    Invalid(String),
}
pub(crate) struct Profile {
    pub image: super::ImageConfig,
    pub hidden: i32,
    pub intermediate: i32,
    pub theta: f64,
    pub large_moe: bool,
}
/// Exact separately addressable vision source; no generic `clip` alias authority.
#[derive(Debug, Clone)]
pub struct VisionGgufPlan {
    fingerprints: std::sync::Arc<oi_kit_inference_checkpoint::artifact::ArtifactFingerprintSource>,
    checkpoint: GgufCheckpointPlan,
    resolution: oi_kit_inference_checkpoint::validation::ResolvedCheckpointPlan,
    mapping: Vec<oi_kit_inference_gguf::TranslatedTensorLayout>,
}
impl VisionGgufPlan {
    /// Opens the pinned companion and checks its complete fingerprint, geometry,
    /// processor metadata, and tensor encodings before native materialization.
    pub(crate) fn open(
        path: impl AsRef<std::path::Path>,
        config: &Profile,
    ) -> Result<(Checkpoint, Self), ConfigError> {
        let invalid = |message: String| ConfigError::Invalid(message);
        let primary_guard =
            oi_kit_inference_checkpoint::artifact::ArtifactFingerprintSource::new([
                oi_kit_inference_checkpoint::artifact::ArtifactFile::new(
                    "gguf.vision",
                    path.as_ref(),
                ),
            ])
            .map_err(|e| invalid(e.to_string()))?;
        let checkpoint = Checkpoint::open(path.as_ref()).map_err(|e| invalid(e.to_string()))?;
        primary_guard
            .validate_unchanged()
            .map_err(|e| invalid(e.to_string()))?;
        let plan = Self::from_checkpoint(&checkpoint, config)?;
        Ok((checkpoint, plan))
    }
    /// Checks causal projector metadata or the content-pinned diffusion companion.
    pub(crate) fn from_checkpoint(
        checkpoint: &Checkpoint,
        config: &Profile,
    ) -> Result<Self, ConfigError> {
        let invalid = |message: String| ConfigError::Invalid(message);
        let fingerprints = oi_kit_inference_checkpoint::artifact::ArtifactFingerprintSource::new(
            checkpoint
                .shards()
                .iter()
                .enumerate()
                .map(|(index, shard)| {
                    oi_kit_inference_checkpoint::artifact::ArtifactFile::new(
                        format!("gguf.vision.{index}"),
                        shard.path(),
                    )
                }),
        )
        .map_err(|e| invalid(e.to_string()))?;
        let members = fingerprints
            .fingerprint()
            .map_err(|e| invalid(e.to_string()))?;
        let member = &members[0];
        let digest = member
            .digest()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        if config.image.causal {
            let metadata = checkpoint.metadata();
            if (metadata
                .get("general.name")
                .and_then(MetadataValue::as_str)
                .is_none()
                || (config.image.projector.spatial.is_some()
                    && metadata.get("general.type").and_then(MetadataValue::as_str)
                        == Some("clip-vision")))
                && (members.len() != 1
                    || digest != "26594528d61f4a10e39e3d72ab44a784a2213a7c710ee93d5cb55e60cf6b5c78")
            {
                return Err(invalid(
                    "unknown anonymous or legacy Pixtral companion".into(),
                ));
            }
            return Self::admit(checkpoint, config, std::sync::Arc::new(fingerprints));
        }
        if members.len() != 1
            || member.length() != 857_077_888
            || digest != "0705006bdaac2a3e330a9e0b80767653fce5a07fedd99995c869082b0278ff75"
        {
            let digest =
                oi_kit_inference_checkpoint::gguf_fingerprint::fingerprint_gguf_catalog(checkpoint)
                    .map_err(|e| invalid(e.to_string()))?;
            let hash = digest
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>();
            if hash != "195f488cd774120cd1812734984764936fa25d7bfee25f5bc675176683d4495c" {
                return Err(invalid(
                    "vision GGUF has no retained Nemotron companion provenance".into(),
                ));
            }
        }
        Self::admit(checkpoint, config, std::sync::Arc::new(fingerprints))
    }

    fn admit(
        checkpoint: &Checkpoint,
        config: &Profile,
        fingerprints: std::sync::Arc<
            oi_kit_inference_checkpoint::artifact::ArtifactFingerprintSource,
        >,
    ) -> Result<Self, ConfigError> {
        let invalid = |message: String| ConfigError::Invalid(message);
        let vision = &config.image.vision;
        let metadata = checkpoint.metadata();
        // The early Small 3.1 export labels its Pixtral companion clip-vision
        // and sets the generic GELU flag. The tower uses the pinned SiLU MLP.
        let direct = config.image.projector.spatial.is_none();
        let legacy = config.image.causal
            && config.hidden == 5120
            && config.theta == 1e9
            && config.intermediate == 32768
            && metadata.get("general.type").and_then(MetadataValue::as_str) == Some("clip-vision");
        for (key, expected) in [
            ("general.architecture", "clip"),
            (
                "general.type",
                if legacy
                    || (direct
                        && metadata.get("general.type").and_then(MetadataValue::as_str)
                            == Some("clip-vision"))
                {
                    "clip-vision"
                } else {
                    "mmproj"
                },
            ),
            ("clip.projector_type", "pixtral"),
        ] {
            if metadata.get(key).and_then(MetadataValue::as_str) != Some(expected) {
                return Err(invalid(format!(
                    "vision GGUF {key} differs from the pinned companion"
                )));
            }
        }
        for key in [
            "clip.has_vision_encoder",
            if legacy {
                "clip.use_gelu"
            } else {
                "clip.use_silu"
            },
        ] {
            if metadata.get(key).and_then(MetadataValue::as_bool) != Some(true) {
                return Err(invalid(format!(
                    "vision GGUF {key} differs from Pixtral equations"
                )));
            }
        }
        for (key, expected) in [
            ("clip.vision.projection_dim", i64::from(config.hidden)),
            ("clip.vision.image_size", i64::from(vision.image_size)),
            ("clip.vision.patch_size", i64::from(vision.patch_size)),
            (
                "clip.vision.embedding_length",
                i64::from(vision.hidden_size),
            ),
            (
                "clip.vision.feed_forward_length",
                i64::from(vision.intermediate_size),
            ),
            (
                "clip.vision.block_count",
                i64::from(vision.num_hidden_layers),
            ),
            (
                "clip.vision.attention.head_count",
                i64::from(vision.num_attention_heads),
            ),
            (
                "clip.vision.spatial_merge_size",
                i64::from(config.image.spatial_merge_size),
            ),
        ] {
            if direct && key == "clip.vision.spatial_merge_size" && !metadata.contains_key(key) {
                continue;
            }
            // The Large 3 conversion records the decoder FFN width. The
            // projection matrices and break embedding still use the residual width.
            if config.large_moe
                && key == "clip.vision.projection_dim"
                && metadata.get(key).and_then(MetadataValue::as_i64) == Some(16384)
            {
                continue;
            }
            // Devstral Small 2 exports the FFN width in this field. The
            // projection tensors and marker must still match the decoder.
            if key == "clip.vision.projection_dim"
                && config.image.causal
                && config.hidden == 5120
                && config.intermediate == 32768
                && config.theta == 1e8
                && metadata.get("general.name").and_then(MetadataValue::as_str)
                    == Some("Devstral-Small-2-24B-Instruct-2512")
                && metadata.get(key).and_then(MetadataValue::as_i64) == Some(32768)
            {
                continue;
            }
            if metadata.get(key).and_then(MetadataValue::as_i64) != Some(expected) {
                return Err(invalid(format!(
                    "vision GGUF {key} differs from admitted geometry"
                )));
            }
        }
        if config.image.causal {
            for (key, expected) in [
                (
                    "clip.vision.image_mean",
                    [0.48145466, 0.4578275, 0.40821073],
                ),
                (
                    "clip.vision.image_std",
                    [0.26862954, 0.261_302_6, 0.275_777_1],
                ),
            ] {
                if !matches!(
                    metadata.get(key).and_then(MetadataValue::as_array),
                    Some(oi_kit_inference_gguf::MetadataArray::Float32(values))
                        if values.as_slice() == expected
                ) {
                    return Err(invalid(format!(
                        "vision GGUF {key} differs from Pixtral normalization"
                    )));
                }
            }
        }
        let epsilon = metadata
            .get("clip.vision.attention.layer_norm_epsilon")
            .and_then(MetadataValue::as_f32);
        // These conversions record the projector's RMS epsilon here. Pixtral
        // still uses 1e-5 for the tower's pre-norm and transformer blocks.
        let projector_epsilon = config.large_moe
            || (config.image.causal
                && config.hidden == 4096
                && metadata.get("general.name").and_then(MetadataValue::as_str)
                    == Some("Leanstral 1.5 119B A6B"));
        let expected = if projector_epsilon { 1e-6 } else { 1e-5 };
        if epsilon.is_none_or(|x| !x.is_finite() || (x - expected).abs() > 1e-11) {
            return Err(invalid(
                "vision GGUF RMS epsilon differs from Pixtral equations".into(),
            ));
        }
        use oi_kit_inference_nn::DeclareLogicalParameters;
        let declaration = super::vision::specs::VisionSpec::new(&config.image)
            .map_err(|e| invalid(e.to_string()))?;
        let mut tensors = Vec::new();
        for tensor in declaration
            .logical_parameters()
            .map_err(|e| invalid(e.to_string()))?
        {
            let key = tensor.parameter.id.as_str();
            let physical = physical_name(key)
                .ok_or_else(|| invalid(format!("no Pixtral GGUF source for {}", key)))?;
            tensors.push(GgufTensorConstraint::required(
                physical,
                tensor.shape.clone(),
                if config.image.causal && tensor.shape.len() > 1 {
                    GgufTypeConstraint::OneOf(vec![GgmlType::F16, GgmlType::Bf16, GgmlType::F32])
                } else {
                    GgufTypeConstraint::Exact(if tensor.shape.len() == 1 {
                        GgmlType::F32
                    } else {
                        GgmlType::F16
                    })
                },
            ));
        }
        let mut marker = GgufTensorConstraint::required(
            "v.token_embd.img_break",
            vec![config.hidden as usize],
            GgufTypeConstraint::Exact(GgmlType::F32),
        );
        marker.role = TensorRole::ArtifactMetadata;
        tensors.push(marker);
        let plan = GgufCheckpointPlan::new(
            "Pixtral vision and projection companion",
            tensors,
            Vec::new(),
            CatalogPolicy::strict(),
        )
        .map_err(|e| invalid(e.to_string()))?;
        let resolution =
            oi_kit_inference_checkpoint::validation::resolve_gguf_plan(checkpoint, &plan)
                .map_err(|issues| invalid(format!("Pixtral GGUF tensor admission: {issues:?}")))?;
        let mapping = checkpoint
            .translated_outputs(|key| {
                let canonical = canonical_name(key).unwrap_or_else(|| key.to_owned());
                if let Some((index, field)) = vision_pair(&canonical) {
                    format!("nemotron.gguf.pixtral.layers.{index}.{field}.weight")
                } else {
                    canonical
                }
            })
            .map_err(|e| invalid(e.to_string()))?;
        Ok(Self {
            fingerprints,
            checkpoint: plan,
            resolution,
            mapping,
        })
    }
    /// Constructs exact lazy sources and checks continuity with the hashed
    /// member after the store captures guards for all future bounded leases.
    pub fn into_source(
        self,
        checkpoint: Checkpoint,
        max_cached_readers: usize,
    ) -> Result<oi_kit_inference_checkpoint::gguf_store::GgufWeightStore, ConfigError> {
        let source = oi_kit_inference_checkpoint::gguf_store::GgufWeightStoreBuilder::default()
            .max_cached_readers(max_cached_readers)
            .and_then(|builder| {
                builder.add_resolved_checkpoint(checkpoint, &self.resolution, &self.mapping)
            })
            .and_then(|builder| builder.build())
            .map_err(|e| ConfigError::Invalid(e.to_string()))?;
        self.fingerprints
            .validate_unchanged()
            .map_err(|e| ConfigError::Invalid(e.to_string()))?;
        Ok(source)
    }
    /// Strict physical companion catalog, including validated marker metadata.
    pub fn checkpoint(&self) -> &GgufCheckpointPlan {
        &self.checkpoint
    }
    /// Exact resolved companion roles.
    pub fn resolution(&self) -> &oi_kit_inference_checkpoint::validation::ResolvedCheckpointPlan {
        &self.resolution
    }
    /// Canonical source identities; Q/K retain explicit conversion coordinates.
    pub fn mapping(&self) -> &[oi_kit_inference_gguf::TranslatedTensorLayout] {
        &self.mapping
    }
}

fn physical_name(canonical: &str) -> Option<String> {
    for (source, target) in direct_names() {
        if canonical == target {
            return Some(source.into());
        }
    }
    let rest = canonical.strip_prefix("model.vision_tower.transformer.layers.")?;
    let (index, field) = rest.split_once('.')?;
    index.parse::<usize>().ok()?;
    for (source, target) in layer_names() {
        if field == format!("{target}.weight") {
            return Some(format!("v.blk.{index}.{source}.weight"));
        }
    }
    None
}
fn canonical_name(source: &str) -> Option<String> {
    for (key, target) in direct_names() {
        if source == key {
            return Some(target.into());
        }
    }
    let rest = source.strip_prefix("v.blk.")?;
    let (index, field) = rest.split_once('.')?;
    index.parse::<usize>().ok()?;
    for (key, target) in layer_names() {
        if field == format!("{key}.weight") {
            return Some(format!(
                "model.vision_tower.transformer.layers.{index}.{target}.weight"
            ));
        }
    }
    None
}
pub(crate) fn vision_pair(canonical: &str) -> Option<(&str, &str)> {
    let rest = canonical.strip_prefix("model.vision_tower.transformer.layers.")?;
    let (index, suffix) = rest.split_once('.')?;
    let field = match suffix {
        "attention.q_proj.weight" => "q_proj",
        "attention.k_proj.weight" => "k_proj",
        _ => return None,
    };
    Some((index, field))
}
fn direct_names() -> [(&'static str, &'static str); 9] {
    [
        (
            "v.patch_embd.weight",
            "model.vision_tower.patch_conv.weight",
        ),
        ("v.pre_ln.weight", "model.vision_tower.ln_pre.weight"),
        ("mm.1.bias", "model.multi_modal_projector.linear_1.bias"),
        ("mm.2.bias", "model.multi_modal_projector.linear_2.bias"),
        ("mm.1.weight", "model.multi_modal_projector.linear_1.weight"),
        ("mm.2.weight", "model.multi_modal_projector.linear_2.weight"),
        (
            "mm.input_norm.weight",
            "model.multi_modal_projector.norm.weight",
        ),
        (
            "mm.patch_merger.weight",
            "model.multi_modal_projector.patch_merger.merging_layer.weight",
        ),
        (
            "v.token_embd.img_break",
            "nemotron.gguf.image_break_metadata",
        ),
    ]
}
fn layer_names() -> [(&'static str, &'static str); 9] {
    [
        ("attn_q", "attention.q_proj"),
        ("attn_k", "attention.k_proj"),
        ("attn_v", "attention.v_proj"),
        ("attn_out", "attention.o_proj"),
        ("ln1", "attention_norm"),
        ("ln2", "ffn_norm"),
        ("ffn_gate", "feed_forward.gate_proj"),
        ("ffn_up", "feed_forward.up_proj"),
        ("ffn_down", "feed_forward.down_proj"),
    ]
}
