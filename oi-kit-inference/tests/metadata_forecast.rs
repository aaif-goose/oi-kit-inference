//! Architecture inspection and facade forecast parity with cold mock facts.
use oi_kit_inference::api::*;
use oi_kit_inference_architectures::PreparationMechanismProvider;
use oi_kit_inference_core::communication::CommunicationCapabilities;
use oi_kit_inference_core::{
    MediaFeatureAvailability, ModelConfigurationResolver, PreparationMechanismCapabilities,
    SessionCapabilities,
};
use oi_kit_inference_runtime::*;
use std::collections::BTreeMap;

struct Mechanisms;
impl ReplicatedTextMechanismSupport for Mechanisms {
    fn facts(&self, _: StateComponentPlacement) -> BackendMechanismFacts {
        BackendMechanismFacts::new(
            oi_kit_inference_nn::NeuralOperatorCapabilities::ALL,
            [
                WeightResidencyMechanism::Resident,
                WeightResidencyMechanism::Windowed,
                WeightResidencyMechanism::DiskStreamed,
            ],
            StateLifecycleCapabilities::new()
                .with_transactions(true, true)
                .with_reset(true)
                .with_prompt_cache(true)
                .with_observation_retention(true),
        )
        .with_exact_completion(true)
        .with_session(SessionCapabilities::new(true, true, true))
        .with_chunked_prefill(true)
        .with_grouped_operations([GroupedOperationRequirement::GatedProduct])
    }
    fn supports_direct(&self, _: &WeightLoweringDescriptor) -> bool {
        true
    }
    fn supports_transform(&self, _: &WeightLoweringDescriptor) -> bool {
        true
    }
    fn floating_state_dtype(
        &self,
        _: &oi_kit_inference_core::checkpoint::TensorDtype,
    ) -> Option<StateStorageDtype> {
        Some(StateStorageDtype::F32)
    }
    fn supports_state_component(
        &self,
        _: &[oi_kit_inference_core::cache::StateTensorDimension],
        _: StateStorageDtype,
        _: StateComponentPlacement,
    ) -> bool {
        true
    }
}
impl PreparationMechanismProvider for Mechanisms {
    fn preparation_capabilities(&self) -> PreparationMechanismCapabilities {
        let mut caps = PreparationMechanismCapabilities::new(true, true)
            .with_safetensors_quantization(true, true)
            .with_gguf_quantized_loading(true)
            .with_input_modalities(oi_kit_inference_core::InputModalities {
                text: true,
                image: false,
                audio: false,
                video: false,
            })
            .with_exact_completion(true)
            .with_session(SessionCapabilities::new(true, true, true));
        for residency in [
            oi_kit_inference_core::ResidencyRequest::FullyResident,
            oi_kit_inference_core::ResidencyRequest::LayerwiseHost,
            oi_kit_inference_core::ResidencyRequest::DenseDiskStream,
        ] {
            caps = caps.with_residency(residency, true);
        }
        caps
    }
    fn supports_grouped_operation(&self, _: GroupedOperationRequirement) -> bool {
        true
    }
    fn replicated_text_capabilities(
        &self,
        r: &ReplicatedTextRequirements,
        q: &ReplicatedTextSelectionRequest,
    ) -> BackendMechanismCapabilities {
        synthesize_replicated_text_capabilities(r, q, self)
    }
    fn processor_capabilities(&self) -> MediaPrimitiveCapabilities {
        MediaPrimitiveCapabilities::new(
            [],
            [oi_kit_inference_core::InputModality::Text],
            [],
            [],
            u64::MAX,
        )
    }
    fn speculative_capabilities(&self) -> SpeculativeMechanismCapabilities {
        SpeculativeMechanismCapabilities::new([])
    }
    fn communication_capabilities(&self) -> CommunicationCapabilities {
        CommunicationCapabilities::new([]).unwrap()
    }
    fn recipe_materialization_workspace<
        C: oi_kit_inference_checkpoint::recipe::RecipeCatalog + ?Sized,
    >(
        &self,
        recipe: &oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        source: &C,
    ) -> Result<u64, String> {
        recipe
            .peak_materialization_bytes(source)
            .map_err(|e| e.to_string())
    }
}
const MEDIA: MediaFeatureAvailability = MediaFeatureAvailability {
    image: false,
    audio: false,
};
fn provenance() -> MetadataProvenance {
    MetadataProvenance {
        source: "not-a-local-checkpoint".into(),
        revision: "immutable-fixture-digest".into(),
    }
}
fn config() -> serde_json::Value {
    serde_json::json!({"model_type":"llama", "hidden_size":32,"num_hidden_layers":2,"intermediate_size":64,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"rms_norm_eps":0.00001,"vocab_size":32,"max_position_embeddings":4096,"rope_theta":10000.0,"tie_word_embeddings":false})
}
fn k2_config() -> serde_json::Value {
    let mut config = config();
    config["model_type"] = serde_json::json!("k2_horizon");
    config["layernorm_num_groups"] = serde_json::json!(2);
    config["query_key_norm"] = serde_json::json!(true);
    config["attention_gate_func"] = serde_json::json!("softplus");
    config["attention_bias"] = serde_json::json!(true);
    config
}
fn safetensors_fixture(split: bool) -> (tempfile::TempDir, ArtifactMetadata) {
    safetensors_fixture_with_config(split, config())
}
fn safetensors_fixture_with_config(
    split: bool,
    config: serde_json::Value,
) -> (tempfile::TempDir, ArtifactMetadata) {
    safetensors_fixture_with_names(split, config, |tensor| tensor.key.clone())
}
/// Writes each admitted tensor under the physical name chosen by `physical`.
fn safetensors_fixture_with_names(
    split: bool,
    config: serde_json::Value,
    physical: impl Fn(&oi_kit_inference_checkpoint::schema::SafetensorsTensorConstraint) -> String,
) -> (tempfile::TempDir, ArtifactMetadata) {
    let root = tempfile::tempdir().unwrap();
    let resolved = oi_kit_inference_architectures::configuration::MODEL_CONFIGURATIONS
        .resolve_safetensors(&config)
        .unwrap();
    let plan = resolved
        .architecture_plan()
        .safetensors_architecture()
        .unwrap()
        .checkpoint();
    let constraints = plan
        .common_tensors
        .iter()
        .chain(
            plan.layout_groups
                .iter()
                .filter_map(|g| g.variants.first())
                .flat_map(|v| &v.tensors),
        )
        .collect::<Vec<_>>();
    let mut headers = Vec::new();
    let mut weight_map = BTreeMap::new();
    for shard in 0..if split { 2 } else { 1 } {
        let member = if split {
            format!("weights-{shard}.safetensors")
        } else {
            "model.safetensors".into()
        };
        let mut offset = 0;
        let mut header = serde_json::Map::new();
        for (i, tensor) in constraints.iter().enumerate() {
            if split && i % 2 != shard {
                continue;
            }
            let dtype = if matches!(
                tensor.dtype,
                oi_kit_inference_checkpoint::schema::StoredDtypeConstraint::Exact(
                    oi_kit_inference_checkpoint::StoredDtype::U32
                )
            ) {
                "U32"
            } else {
                "F32"
            };
            let size = tensor.shape.iter().product::<usize>() * 4;
            let name = physical(tensor);
            header.insert(name.clone(), serde_json::json!({"dtype":dtype, "shape":tensor.shape,"data_offsets":[offset,offset+size]}));
            weight_map.insert(name, member.clone());
            offset += size;
        }
        let json = serde_json::to_vec(&header).unwrap();
        let bytes = [
            (json.len() as u64).to_le_bytes().as_slice(),
            json.as_slice(),
        ]
        .concat();
        // Preserve the validated file length even for production-scale
        // geometry without allocating or writing tensor payloads.
        use std::io::Write;
        let file_len = (bytes.len() + offset) as u64;
        let mut file = std::fs::File::create(root.path().join(&member)).unwrap();
        file.write_all(&bytes).unwrap();
        file.set_len(file_len).unwrap();
        headers.push(SafetensorsHeader {
            member,
            bytes,
            file_len,
        });
    }
    let index = serde_json::to_vec(&serde_json::json!({"weight_map":weight_map})).unwrap();
    let config = serde_json::to_vec(&config).unwrap();
    if split {
        std::fs::write(root.path().join("model.safetensors.index.json"), &index).unwrap();
    }
    std::fs::write(root.path().join("config.json"), &config).unwrap();
    (
        root,
        ArtifactMetadata {
            provenance: provenance(),
            checkpoint: CheckpointMetadata::SafeTensors {
                config,
                index: split.then_some(index),
                headers,
            },
            sidecars: BTreeMap::new(),
        },
    )
}
fn assert_forecast_parity(
    local: &ModelInspectionOutcome,
    remote: &ModelInspectionOutcome,
    options: &GenerationMemoryOptions,
) -> GenerationForecast {
    let calibration = Default::default();
    let local = forecast_inspected_generation(local, options, &calibration).unwrap();
    let remote = forecast_inspected_generation(remote, options, &calibration).unwrap();
    assert_eq!(local.request, remote.request);
    assert_eq!(local.estimate, remote.estimate);
    assert_eq!(local.execution, remote.execution);
    remote
}

fn assert_parity(local: ModelInspectionOutcome, remote: ModelInspectionOutcome) {
    assert!(local.report().is_loadable(), "{:?}", local.report().issues);
    assert!(
        remote.report().is_compatible(),
        "{:?}",
        remote.report().issues
    );
    assert!(!remote.report().is_loadable());
    assert_eq!(
        remote.report().metadata_provenance.as_ref(),
        Some(&provenance())
    );
    assert_eq!(
        local.report().resources.materialized_parameter_bytes,
        remote.report().resources.materialized_parameter_bytes
    );
    assert_eq!(
        local.report().preparation_admission,
        remote.report().preparation_admission
    );
    for positions in [4, 128, 2000] {
        let mut options = GenerationMemoryOptions::new(
            oi_kit_inference_core::InputTokenCount::text(positions),
            GenerationMemoryPlacement::Unified,
        );
        options.max_output_tokens = Some(32);
        options.budget.available_bytes = Some(1 << 30);
        let remote = assert_forecast_parity(&local, &remote, &options);
        assert!(remote
            .request
            .domains
            .iter()
            .flat_map(|domain| &domain.executions)
            .filter_map(|execution| execution.execution_topology.as_ref())
            .all(|topology| topology.projection_storage.is_empty()));
    }
    let selected = remote.clone().into_selected().unwrap();
    let (inspection, preparation) = selected.into_parts();
    assert!(matches!(
        oi_kit_inference_core::ModelPreparationPlan::from_retained_admission(
            inspection.clone(),
            preparation.admission()
        ),
        Err(oi_kit_inference_core::artifact::ArtifactError::MetadataOnly)
    ));
    assert!(matches!(
        oi_kit_inference_core::plan_model_preparation(
            inspection,
            Default::default(),
            Default::default()
        ),
        Err(oi_kit_inference_core::artifact::ArtifactError::MetadataOnly)
    ));
    assert!(oi_kit_inference_architectures::prepare_inspected_model_sources(remote).is_err());
}
#[test]
fn supplied_safetensors_headers_match_local_forecasts_without_files() {
    // With several equal-sized layers, a resident loader can stage the active
    // group without keeping a second checkpoint-sized host allocation.
    let mut layered = config();
    layered["num_hidden_layers"] = serde_json::json!(8);
    for split in [false, true] {
        for layers in [
            LayerWeightResidency::FullyResident,
            LayerWeightResidency::LayerwiseHost(Default::default()),
            LayerWeightResidency::DenseDiskStream(
                DenseDiskStreamLoadOptions::new(1 << 20, 1 << 20, 2, 1).unwrap(),
            ),
        ] {
            let (root, metadata) = safetensors_fixture_with_config(split, layered.clone());
            let request = NormalizedLoadRequest::default()
                .with_weight_residency(WeightResidency::with_layers(layers));
            let local = oi_kit_inference_architectures::inspect_model(
                root.path(),
                &request,
                &Mechanisms,
                MEDIA,
            );
            root.close().unwrap();
            let remote = inspect_model_metadata(&metadata, &request, &Mechanisms, MEDIA);
            let options = GenerationMemoryOptions::new(
                oi_kit_inference_core::InputTokenCount::text(4),
                GenerationMemoryPlacement::Separate {
                    device: "discrete".into(),
                },
            );
            let forecast = assert_forecast_parity(&local, &remote, &options);
            // This dense fixture has only weight materialization in generation staging.
            let staging = if layers.is_fully_resident() {
                0
            } else {
                let bytes = remote
                    .selected()
                    .unwrap()
                    .memory_materialization_workspace()
                    .value()
                    .unwrap()
                    .concurrent_workspace_bytes()
                    .unwrap();
                assert!(bytes > 0);
                bytes
            };
            for pool in [MemoryDomain::Host, MemoryDomain::Device("discrete".into())] {
                let domain = forecast
                    .request
                    .domains
                    .iter()
                    .find(|d| d.domain == pool)
                    .unwrap();
                if pool == MemoryDomain::Host && layers.is_fully_resident() {
                    let stored = remote
                        .report()
                        .resources
                        .stored_tensor_bytes
                        .value()
                        .unwrap();
                    let host_peak = domain.loading_peak.upper_bytes.unwrap();
                    assert!(host_peak > 0 && host_peak < *stored);
                }
                assert_eq!(
                    domain.staging.upper_bytes,
                    Some(staging),
                    "{pool:?}, {layers:?}"
                );
            }
            assert_parity(local, remote);
        }
    }
    // Repeated invocations share checkpoint sources while forecasting independent state.
    let mut repeated = config();
    repeated["model_type"] = serde_json::json!("nanbeige");
    repeated["num_loops"] = serde_json::json!(3);
    repeated["quantization"] = serde_json::json!({"group_size":32,"bits":4});
    let (root, metadata) = safetensors_fixture_with_config(false, repeated);
    let request = NormalizedLoadRequest::default().with_weight_residency(
        WeightResidency::with_layers(LayerWeightResidency::LayerwiseHost(Default::default())),
    );
    let local =
        oi_kit_inference_architectures::inspect_model(root.path(), &request, &Mechanisms, MEDIA);
    root.close().unwrap();
    assert_parity(
        local,
        inspect_model_metadata(&metadata, &request, &Mechanisms, MEDIA),
    );
    let mut qwen = config();
    qwen["model_type"] = serde_json::json!("qwen3");
    qwen["tie_word_embeddings"] = serde_json::json!(true);
    qwen["quantization"] = serde_json::json!({"group_size":32,"bits":4});
    let (root, metadata) = safetensors_fixture_with_config(false, qwen);
    let request = NormalizedLoadRequest::default().with_weight_residency(
        WeightResidency::with_layers(LayerWeightResidency::DenseDiskStream(
            DenseDiskStreamLoadOptions::new(1 << 20, 1 << 20, 2, 1).unwrap(),
        )),
    );
    let local =
        oi_kit_inference_architectures::inspect_model(root.path(), &request, &Mechanisms, MEDIA);
    root.close().unwrap();
    assert_parity(
        local,
        inspect_model_metadata(&metadata, &request, &Mechanisms, MEDIA),
    );
    let (root, metadata) = safetensors_fixture_with_config(false, k2_config());
    let request = NormalizedLoadRequest::default().with_weight_residency(
        WeightResidency::with_layers(LayerWeightResidency::LayerwiseHost(Default::default())),
    );
    let local =
        oi_kit_inference_architectures::inspect_model(root.path(), &request, &Mechanisms, MEDIA);
    root.close().unwrap();
    assert_parity(
        local,
        inspect_model_metadata(&metadata, &request, &Mechanisms, MEDIA),
    );
}
#[test]
fn malformed_metadata_returns_diagnostics_without_selection() {
    let (root, mut metadata) = safetensors_fixture(true);
    root.close().unwrap();
    let CheckpointMetadata::SafeTensors { headers, .. } = &mut metadata.checkpoint else {
        unreachable!()
    };
    headers.pop();
    let outcome = inspect_model_metadata(
        &metadata,
        &NormalizedLoadRequest::default(),
        &Mechanisms,
        MEDIA,
    );
    assert!(outcome.selected().is_none());
    assert!(!outcome.report().is_compatible());
    assert!(!outcome.report().issues.is_empty());
    assert_eq!(
        outcome.report().metadata_provenance.as_ref(),
        Some(&provenance())
    );
}

fn gguf_fixture(
    encoding: oi_kit_inference_gguf::GgmlType,
    split: bool,
    family: &str,
) -> (tempfile::TempDir, std::path::PathBuf, ArtifactMetadata) {
    use oi_kit_inference_gguf::{GgmlType, MetadataValue as V, TensorInput, Writer};
    let root = tempfile::tempdir().unwrap();
    let plan = if family == "qwen3" {
        let mut config = config();
        config["model_type"] = serde_json::json!("qwen3");
        let args =
            oi_kit_inference_architectures::qwen::model_args_from_config_value(&config).unwrap();
        let declaration = oi_kit_inference_architectures::qwen::Declaration::new(args).unwrap();
        oi_kit_inference_architectures::qwen::gguf_plan(&declaration).unwrap()
    } else if family == "k2-horizon" {
        let args =
            oi_kit_inference_architectures::k2_horizon::model_args_from_config_value(&k2_config())
                .unwrap();
        let declaration =
            oi_kit_inference_architectures::k2_horizon::Declaration::new(args).unwrap();
        oi_kit_inference_architectures::k2_horizon::gguf_plan(&declaration).unwrap()
    } else {
        let args =
            oi_kit_inference_architectures::llama::model_args_from_config_value(&config()).unwrap();
        let declaration =
            oi_kit_inference_architectures::decoder::DecoderDeclaration::new(&args).unwrap();
        oi_kit_inference_architectures::llama::gguf_plan(&args, &declaration).unwrap()
    };
    let tensors = plan
        .common_tensors
        .iter()
        .chain(
            plan.layout_groups
                .iter()
                .filter_map(|g| g.variants.first())
                .flat_map(|v| &v.tensors),
        )
        .filter(|t| family == "llama" || t.key != "rope_freqs.weight")
        .map(|t| {
            let dtype = if t.shape.len() == 2 {
                encoding
            } else {
                GgmlType::F32
            };
            let (block, bytes) = dtype.block_and_bytes().unwrap();
            let elements = t.shape.iter().product::<usize>();
            let bytes = if t.key == "rope_freqs.weight" {
                (0..elements)
                    .flat_map(|pair| (1.0_f32 + pair as f32 / 4.0).to_le_bytes())
                    .collect()
            } else {
                vec![0; elements / block as usize * bytes as usize]
            };
            (
                t.key.clone(),
                t.shape.iter().rev().map(|n| *n as u64).collect::<Vec<_>>(),
                dtype,
                bytes,
            )
        })
        .collect::<Vec<_>>();
    let metadata: BTreeMap<String, V> = BTreeMap::from([
        ("general.architecture".into(), V::String("llama".into())),
        ("llama.block_count".into(), V::Uint32(2)),
        ("llama.embedding_length".into(), V::Uint32(32)),
        ("llama.feed_forward_length".into(), V::Uint32(64)),
        ("llama.attention.head_count".into(), V::Uint32(2)),
        ("llama.attention.head_count_kv".into(), V::Uint32(1)),
        (
            "llama.attention.layer_norm_rms_epsilon".into(),
            V::Float32(1e-5),
        ),
        ("llama.vocab_size".into(), V::Uint32(32)),
        ("llama.context_length".into(), V::Uint32(4096)),
        ("llama.rope.freq_base".into(), V::Float32(10000.0)),
    ]);
    let mut metadata = metadata
        .into_iter()
        .map(|(key, value)| (key.replace("llama.", &format!("{family}.")), value))
        .collect::<BTreeMap<_, _>>();
    metadata.insert("general.architecture".into(), V::String(family.into()));
    if family == "nanbeige" {
        metadata.insert("nanbeige.num_loops".into(), V::Uint32(3));
        metadata.insert("nanbeige.skip_loop_final_norm".into(), V::Bool(false));
    }
    if family == "k2-horizon" {
        metadata.insert("k2-horizon.attention.key_length".into(), V::Uint32(16));
        metadata.insert(
            "k2-horizon.attention.group_norm_groups".into(),
            V::Uint32(2),
        );
    }
    let mut headers = Vec::new();
    let count = if split { 2 } else { 1 };
    for shard in 0..count {
        let member = if split {
            format!("model-{:05}-of-00002.gguf", shard + 1)
        } else {
            "model.gguf".into()
        };
        let inputs = tensors
            .iter()
            .enumerate()
            .filter(|(i, _)| i % count == shard)
            .map(|(_, (name, dimensions, dtype, data))| TensorInput {
                name,
                dimensions,
                ggml_type: *dtype,
                data,
            })
            .collect::<Vec<_>>();
        let mut metadata = metadata.clone();
        if split {
            metadata.extend([
                ("split.no".into(), V::Uint16(shard as u16)),
                ("split.count".into(), V::Uint16(count as u16)),
                (
                    "split.tensors.count".into(),
                    V::Uint64(tensors.len() as u64),
                ),
            ]);
        }
        let mut bytes = std::io::Cursor::new(Vec::new());
        Writer::default()
            .write(&mut bytes, &metadata, &inputs)
            .unwrap();
        let mut bytes = bytes.into_inner();
        std::fs::write(root.path().join(&member), &bytes).unwrap();
        let reader = oi_kit_inference_gguf::Reader::new(std::io::Cursor::new(&bytes)).unwrap();
        let offset = reader
            .tensors()
            .iter()
            .map(|t| t.data_offset)
            .min()
            .unwrap() as usize;
        let file_len = bytes.len() as u64;
        bytes.truncate(offset);
        headers.push(GgufHeader {
            member,
            bytes,
            file_len,
        });
    }
    let first = root.path().join(&headers[0].member);
    (
        root,
        first,
        ArtifactMetadata {
            provenance: provenance(),
            checkpoint: CheckpointMetadata::Gguf {
                headers,
                companions: Vec::new(),
            },
            sidecars: BTreeMap::new(),
        },
    )
}

#[test]
fn supplied_gguf_headers_match_local_forecasts_without_files() {
    use oi_kit_inference_gguf::GgmlType::*;
    for dtype in [F32, F16, Bf16, Q4_0, Q8_0] {
        for split in [false, true] {
            let (root, first, metadata) = gguf_fixture(dtype, split, "llama");
            let request = NormalizedLoadRequest::default();
            let local =
                oi_kit_inference_architectures::inspect_model(&first, &request, &Mechanisms, MEDIA);
            root.close().unwrap();
            let remote = inspect_model_metadata(&metadata, &request, &Mechanisms, MEDIA);
            assert_parity(local, remote);
        }
    }
    let (root, first, metadata) = gguf_fixture(Q4_0, false, "nanbeige");
    let request = NormalizedLoadRequest::default();
    let local = oi_kit_inference_architectures::inspect_model(&first, &request, &Mechanisms, MEDIA);
    root.close().unwrap();
    assert_parity(
        local,
        inspect_model_metadata(&metadata, &request, &Mechanisms, MEDIA),
    );
    let (root, first, metadata) = gguf_fixture(Q8_0, false, "qwen3");
    let request = NormalizedLoadRequest::default();
    let local = oi_kit_inference_architectures::inspect_model(&first, &request, &Mechanisms, MEDIA);
    root.close().unwrap();
    assert_parity(
        local,
        inspect_model_metadata(&metadata, &request, &Mechanisms, MEDIA),
    );
    let (root, first, metadata) = gguf_fixture(F32, false, "k2-horizon");
    let request = NormalizedLoadRequest::default();
    let local = oi_kit_inference_architectures::inspect_model(&first, &request, &Mechanisms, MEDIA);
    root.close().unwrap();
    assert_parity(
        local,
        inspect_model_metadata(&metadata, &request, &Mechanisms, MEDIA),
    );
}

#[test]
#[ignore = "requires OI_KIT_INFERENCE_METADATA_GGUF pointing to a pinned released text checkpoint"]
fn released_gguf_metadata_forecast_parity() {
    use std::io::Read;
    let path = std::path::PathBuf::from(
        std::env::var_os("OI_KIT_INFERENCE_METADATA_GGUF").expect("OI_KIT_INFERENCE_METADATA_GGUF"),
    );
    let checkpoint = oi_kit_inference_gguf::Checkpoint::open(&path).unwrap();
    let headers = checkpoint
        .shards()
        .iter()
        .map(|shard| {
            let prefix = shard
                .tensors()
                .iter()
                .map(|t| t.descriptor().data_offset)
                .min()
                .unwrap();
            let mut file = std::fs::File::open(shard.path()).unwrap();
            let file_len = file.metadata().unwrap().len();
            let mut bytes = vec![0; prefix as usize];
            file.read_exact(&mut bytes).unwrap();
            GgufHeader {
                member: shard
                    .path()
                    .file_name()
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .to_owned(),
                bytes,
                file_len,
            }
        })
        .collect();
    let metadata = ArtifactMetadata {
        provenance: provenance(),
        checkpoint: CheckpointMetadata::Gguf {
            headers,
            companions: Vec::new(),
        },
        sidecars: BTreeMap::new(),
    };
    let request = NormalizedLoadRequest::default();
    assert_parity(
        oi_kit_inference_architectures::inspect_model(&path, &request, &Mechanisms, MEDIA),
        inspect_model_metadata(&metadata, &request, &Mechanisms, MEDIA),
    );
}

#[test]
fn supplied_affine_safetensors_forecasts_include_quantization_companions() {
    let mut config = config();
    config["quantization"] = serde_json::json!({"group_size":32,"bits":4});
    for split in [false, true] {
        let (root, metadata) = safetensors_fixture_with_config(split, config.clone());
        let request = NormalizedLoadRequest::default();
        let local = oi_kit_inference_architectures::inspect_model(
            root.path(),
            &request,
            &Mechanisms,
            MEDIA,
        );
        root.close().unwrap();
        assert_parity(
            local,
            inspect_model_metadata(&metadata, &request, &Mechanisms, MEDIA),
        );
    }
}

#[cfg(feature = "candle")]
#[path = "metadata_forecast/qwen4_residency.rs"]
mod qwen4_residency;

#[path = "metadata_forecast/automatic.rs"]
mod automatic;

#[path = "metadata_forecast/optional_media.rs"]
mod optional_media;

/// The cold facts above plus those qwen4exp preparation reads: an F32 state
/// representation, addressable table rows and every speculative mechanism.
struct Qwen4Mechanisms;
impl ReplicatedTextMechanismSupport for Qwen4Mechanisms {
    fn facts(&self, placement: StateComponentPlacement) -> BackendMechanismFacts {
        Mechanisms
            .facts(placement)
            .with_prompt_cache(true)
            .with_indexed_movement(true)
            .with_addressable_storage(self.row_lookup_storage())
    }
    fn supports_direct(&self, descriptor: &WeightLoweringDescriptor) -> bool {
        Mechanisms.supports_direct(descriptor)
    }
    fn supports_transform(&self, descriptor: &WeightLoweringDescriptor) -> bool {
        Mechanisms.supports_transform(descriptor)
    }
    fn floating_state_dtype(
        &self,
        source: &oi_kit_inference_core::checkpoint::TensorDtype,
    ) -> Option<StateStorageDtype> {
        ReplicatedTextMechanismSupport::floating_state_dtype(&Mechanisms, source)
    }
    fn supports_state_component(
        &self,
        dimensions: &[oi_kit_inference_core::cache::StateTensorDimension],
        dtype: StateStorageDtype,
        placement: StateComponentPlacement,
    ) -> bool {
        Mechanisms.supports_state_component(dimensions, dtype, placement)
    }
}
impl PreparationMechanismProvider for Qwen4Mechanisms {
    fn floating_state_dtype(
        &self,
        _: &oi_kit_inference_core::checkpoint::TensorDtype,
    ) -> Option<StateStorageDtype> {
        Some(StateStorageDtype::F32)
    }
    fn row_lookup_storage(&self) -> Option<AddressableStorageCapabilities> {
        Some(AddressableStorageCapabilities::new(
            true,
            true,
            true,
            u64::MAX,
        ))
    }
    fn row_lookup_workspace(
        &self,
        _: &RowLookupDescriptor,
    ) -> Result<Option<RowLookupWorkspace>, RowLookupError> {
        Ok(Some(RowLookupWorkspace {
            decode_bytes: 1 << 20,
            scalar_bytes: 0,
        }))
    }
    fn replicated_text_support(&self) -> Option<&dyn ReplicatedTextMechanismSupport> {
        Some(self)
    }
    fn preparation_capabilities(&self) -> PreparationMechanismCapabilities {
        let mut caps = Mechanisms.preparation_capabilities().with_residency(
            oi_kit_inference_core::ResidencyRequest::AddressableParameterBanks,
            true,
        );
        caps.gated_delta_scan =
            Some(oi_kit_inference_core::recurrent::GatedDeltaScanWorkspace::Packed);
        caps
    }
    fn supports_grouped_operation(&self, requirement: GroupedOperationRequirement) -> bool {
        Mechanisms.supports_grouped_operation(requirement)
    }
    fn replicated_text_capabilities(
        &self,
        r: &ReplicatedTextRequirements,
        q: &ReplicatedTextSelectionRequest,
    ) -> BackendMechanismCapabilities {
        synthesize_replicated_text_capabilities(r, q, self)
    }
    fn processor_capabilities(&self) -> MediaPrimitiveCapabilities {
        Mechanisms.processor_capabilities()
    }
    fn speculative_capabilities(&self) -> SpeculativeMechanismCapabilities {
        use oi_kit_inference_core::speculative::SpeculativeMechanism as M;
        SpeculativeMechanismCapabilities::new([
            M::TensorOperations,
            M::NeuralOperations,
            M::GroupedNeuralOperations,
            M::HyperNeuralOperations,
            M::PayloadMaterialization,
            M::LogitsProcessing,
            M::Sampling,
            M::Randomness,
            M::StateStorage,
            M::StorageResidency,
            M::ExactCompletion,
            M::Observation,
            M::Timing,
            M::QueueBinding,
            M::Communication,
            M::Agreement,
            M::Publication,
            M::SameDeviceHandoff,
            M::CrossDeviceTransfer,
        ])
    }
    fn communication_capabilities(&self) -> CommunicationCapabilities {
        Mechanisms.communication_capabilities()
    }
    fn recipe_materialization_workspace<
        C: oi_kit_inference_checkpoint::recipe::RecipeCatalog + ?Sized,
    >(
        &self,
        recipe: &oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        source: &C,
    ) -> Result<u64, String> {
        Mechanisms.recipe_materialization_workspace(recipe, source)
    }
}

/// A copy of the GGUF file at `path` without the metadata key `key`.
fn gguf_without_key(path: &std::path::Path, key: &str) -> (tempfile::TempDir, std::path::PathBuf) {
    let mut reader = oi_kit_inference_gguf::Reader::open(path).unwrap();
    let mut metadata = reader.metadata().clone();
    assert!(metadata.remove(key).is_some(), "{key} is not declared");
    let tensors = reader.tensors().to_vec();
    let data = tensors
        .iter()
        .map(|tensor| reader.read_raw(tensor).unwrap())
        .collect::<Vec<_>>();
    let inputs = tensors
        .iter()
        .zip(&data)
        .map(|(tensor, data)| oi_kit_inference_gguf::TensorInput {
            name: &tensor.name,
            dimensions: &tensor.dimensions,
            ggml_type: tensor.ggml_type,
            data,
        })
        .collect::<Vec<_>>();
    let root = tempfile::tempdir().unwrap();
    let copy = root.path().join("model.gguf");
    oi_kit_inference_gguf::Writer::default()
        .write(std::fs::File::create(&copy).unwrap(), &metadata, &inputs)
        .unwrap();
    (root, copy)
}

/// Without `recurrent_layers` the full-attention interval schedules the
/// target layers only; trailing prediction blocks stay indexed, as in the
/// pinned llama.cpp schedule.
#[test]
fn qwen4_gguf_interval_schedules_admit_an_embedded_head() {
    let request = NormalizedLoadRequest::default();
    for head in [Qwen4Head::None, Qwen4Head::Embedded] {
        let (_root, declared, _) = qwen4_gguf_fixture(head);
        let (_copy_root, interval) =
            gguf_without_key(&declared, "qwen4exp.attention.recurrent_layers");
        let inspect = |path: &std::path::Path| {
            oi_kit_inference_architectures::inspect_model(path, &request, &Qwen4Mechanisms, MEDIA)
        };
        let (declared, interval) = (inspect(&declared), inspect(&interval));
        assert!(
            interval.report().is_loadable(),
            "{:?}",
            interval.report().issues
        );
        assert_eq!(
            interval.report().resources.materialized_parameter_bytes,
            declared.report().resources.materialized_parameter_bytes
        );
    }
}

/// Shapes of a qwen4exp GGUF: the plain target, the target with its
/// prediction head embedded, and a head-only file.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Qwen4Head {
    None,
    Embedded,
    Only,
}

/// A small qwen4exp GGUF with zero payloads: three recurrent layers and one
/// indexed layer, the lexical table on layer 1 and, with a head, one more
/// indexed block with the `nextn.*` fusion and readout tensors.
fn qwen4_gguf_fixture(
    head: Qwen4Head,
) -> (tempfile::TempDir, std::path::PathBuf, ArtifactMetadata) {
    qwen4_gguf_fixture_with(head, [])
}

/// `qwen4_gguf_fixture` with the given `qwen4exp.*` keys added or replaced.
fn qwen4_gguf_fixture_with<const N: usize>(
    head: Qwen4Head,
    keys: [(&str, oi_kit_inference_gguf::MetadataValue); N],
) -> (tempfile::TempDir, std::path::PathBuf, ArtifactMetadata) {
    qwen4_gguf_fixture_of(head, keys, 16, oi_kit_inference_gguf::GgmlType::F32)
}

/// `qwen4_gguf_fixture_with` of hidden size `h`, with the head's fused
/// `nextn.eh_proj` stored as `projection`.
fn qwen4_gguf_fixture_of<const N: usize>(
    head: Qwen4Head,
    keys: [(&str, oi_kit_inference_gguf::MetadataValue); N],
    h: u64,
    projection: oi_kit_inference_gguf::GgmlType,
) -> (tempfile::TempDir, std::path::PathBuf, ArtifactMetadata) {
    use oi_kit_inference_gguf::{GgmlType, MetadataArray as A, MetadataValue as V, Writer};
    let (streams, rank, vocabulary) = (2u64, 4u64, 32u64);
    let width = streams * h;
    let (heads, kv, head_dim, index_heads, index_dim) = (2u64, 1u64, 16u64, 1u64, 16u64);
    let (key_heads, key_dim, value_heads, value_dim) = (1u64, 8u64, 2u64, 8u64);
    let inner = value_heads * value_dim;
    let qkv = 2 * key_heads * key_dim + inner;
    let (experts, expert_ff, shared_ff) = (4u64, 8u64, 8u64);
    let (table_width, hash_heads) = (4u64, 4u64);
    let moduli = vec![5u64, 7, 11, 13];
    let offsets = vec![0u64, 5, 12, 23];
    let table_rows = 36u64;
    let layers = 4u64;
    let mut tensors: Vec<(String, Vec<u64>)> = Vec::new();
    let mut add = |name: String, shape: &[u64]| tensors.push((name, shape.to_vec()));
    let mixer = |add: &mut dyn FnMut(String, &[u64]), prefix: String, inject: bool| {
        add(format!("{prefix}_norm.weight"), &[width]);
        if inject {
            add(
                format!("{prefix}_down_inject.weight"),
                &[rank + streams, width],
            );
        } else {
            add(format!("{prefix}_down.weight"), &[rank, width]);
        }
        add(format!("{prefix}_up.weight"), &[width, rank]);
    };
    let block = |add: &mut dyn FnMut(String, &[u64]), layer: u64, recurrent: bool| {
        let p = format!("blk.{layer}");
        mixer(add, format!("{p}.hc_attn"), true);
        mixer(add, format!("{p}.hc_ffn"), true);
        add(format!("{p}.ffn_gate_inp.weight"), &[experts, h]);
        add(format!("{p}.ffn_gate_inp_shexp.weight"), &[h]);
        add(format!("{p}.ffn_gate_shexp.weight"), &[shared_ff, h]);
        add(format!("{p}.ffn_up_shexp.weight"), &[shared_ff, h]);
        add(format!("{p}.ffn_down_shexp.weight"), &[h, shared_ff]);
        add(
            format!("{p}.ffn_gate_exps.weight"),
            &[experts, expert_ff, h],
        );
        add(format!("{p}.ffn_up_exps.weight"), &[experts, expert_ff, h]);
        add(
            format!("{p}.ffn_down_exps.weight"),
            &[experts, h, expert_ff],
        );
        if recurrent {
            add(format!("{p}.attn_qkv_gate.weight"), &[qkv + inner, h]);
            add(format!("{p}.ssm_a"), &[value_heads]);
            add(format!("{p}.ssm_beta_alpha.weight"), &[2 * value_heads, h]);
            add(format!("{p}.ssm_conv1d.weight"), &[qkv, 4]);
            add(format!("{p}.ssm_dt.bias"), &[value_heads]);
            add(format!("{p}.ssm_norm.weight"), &[value_dim]);
            add(format!("{p}.ssm_out.weight"), &[h, inner]);
            if layer == 1 {
                add(format!("{p}.ple_conv1d.weight"), &[width, 4]);
                add(
                    format!("{p}.ple_key.weight"),
                    &[width, hash_heads * table_width],
                );
                add(
                    format!("{p}.ple_value.weight"),
                    &[h, hash_heads * table_width],
                );
                for norm in ["conv", "key", "query"] {
                    add(format!("{p}.ple_norm_{norm}.weight"), &[width]);
                }
            }
        } else {
            add(format!("{p}.attn_q.weight"), &[2 * heads * head_dim, h]);
            add(format!("{p}.attn_k.weight"), &[kv * head_dim, h]);
            add(format!("{p}.attn_v.weight"), &[kv * head_dim, h]);
            add(format!("{p}.attn_output.weight"), &[h, heads * head_dim]);
            add(format!("{p}.attn_q_norm.weight"), &[head_dim]);
            add(format!("{p}.attn_k_norm.weight"), &[head_dim]);
            add(
                format!("{p}.indexer.q_proj.weight"),
                &[index_heads * index_dim, h],
            );
            add(format!("{p}.indexer.k_proj.weight"), &[index_dim, h]);
            add(format!("{p}.indexer.q_norm.weight"), &[index_dim]);
            add(format!("{p}.indexer.k_norm.weight"), &[index_dim]);
        }
    };
    add("token_embd.weight".into(), &[vocabulary, h]);
    add("output.weight".into(), &[vocabulary, h]);
    if head != Qwen4Head::Only {
        mixer(&mut add, "output_hc".into(), false);
        add(
            "per_layer_token_embd.weight".into(),
            &[table_rows, table_width],
        );
        for layer in 0..layers {
            block(&mut add, layer, !(layer + 1).is_multiple_of(4));
        }
    }
    if head != Qwen4Head::None {
        block(&mut add, layers, false);
        let p = format!("blk.{layers}.nextn");
        add(format!("{p}.eh_proj.weight"), &[h, 2 * h]);
        add(format!("{p}.enorm.weight"), &[h]);
        add(format!("{p}.hnorm.weight"), &[width]);
        mixer(&mut add, format!("{p}.hc_head"), false);
    }
    let blocks = layers + u64::from(head != Qwen4Head::None);
    let indexed = |l: u64| l >= layers || (l + 1).is_multiple_of(4);
    let q = |k: &str| format!("qwen4exp.{k}");
    let u = |v: u64| V::Uint32(v as u32);
    let mut metadata = BTreeMap::from([
        ("general.architecture".into(), V::String("qwen4exp".into())),
        (q("block_count"), u(blocks)),
        (q("context_length"), u(4096)),
        (q("embedding_length"), u(h)),
        (q("attention.head_count"), u(heads)),
        (q("attention.head_count_kv"), u(kv)),
        (q("attention.key_length"), u(head_dim)),
        (q("attention.value_length"), u(head_dim)),
        (q("attention.layer_norm_rms_epsilon"), V::Float32(1e-6)),
        (q("attention.indexer.head_count"), u(index_heads)),
        (q("attention.indexer.key_length"), u(index_dim)),
        (q("attention.indexer.top_k"), u(8)),
        (
            q("attention.compress_ratios"),
            V::Array(A::Int32(
                (0..blocks)
                    .map(|l| if indexed(l) { 4 } else { 0 })
                    .collect(),
            )),
        ),
        (
            q("attention.recurrent_layers"),
            V::Array(A::Bool((0..blocks).map(|l| !indexed(l)).collect())),
        ),
        (q("full_attention_interval"), u(4)),
        (q("expert_count"), u(experts)),
        (q("expert_used_count"), u(2)),
        (q("expert_feed_forward_length"), u(expert_ff)),
        (q("expert_shared_feed_forward_length"), u(shared_ff)),
        (q("hyper_connection.count"), u(streams)),
        (q("hyper_connection.low_rank"), u(rank)),
        (q("rope.dimension_count"), u(8)),
        (
            q("rope.dimension_sections"),
            V::Array(A::Int32(vec![2, 1, 1, 0])),
        ),
        (q("rope.freq_base"), V::Float32(10_000_000.0)),
        (q("ssm.conv_kernel"), u(4)),
        (q("ssm.group_count"), u(key_heads)),
        (q("ssm.inner_size"), u(inner)),
        (q("ssm.state_size"), u(key_dim)),
        (q("ssm.time_step_rank"), u(value_heads)),
    ]);
    if head != Qwen4Head::Only {
        metadata.extend([
            (q("embedding_length_per_layer_input"), u(table_width)),
            (q("ple.conv_kernel"), u(4)),
            (q("ple.eos_token_id"), u(vocabulary - 1)),
            (q("ple.image_token_id"), u(vocabulary - 2)),
            (q("ple.heads_per_ngram"), u(2)),
            (q("ple.ngram_size"), u(3)),
            (q("ple.layers"), V::Array(A::Int32(vec![1]))),
            (q("ple.head_offsets"), V::Array(A::Uint64(offsets))),
            (q("ple.head_vocab_sizes"), V::Array(A::Uint64(moduli))),
            (
                q("ple.layer_multipliers"),
                V::Array(A::Uint64(vec![
                    23703573157769,
                    20109073645365,
                    8052911324071,
                ])),
            ),
        ]);
    }
    if head != Qwen4Head::None {
        metadata.insert(q("nextn_predict_layers"), u(1));
    }
    metadata.extend(keys.into_iter().map(|(key, value)| (q(key), value)));
    let types = tensors
        .iter()
        .map(|(name, _)| {
            if name.ends_with("nextn.eh_proj.weight") {
                projection
            } else {
                GgmlType::F32
            }
        })
        .collect::<Vec<_>>();
    let data = tensors
        .iter()
        .zip(&types)
        .map(|((_, shape), ty)| {
            let (values, bytes) = ty.block_and_bytes().unwrap();
            vec![0u8; (shape.iter().product::<u64>() / values * bytes) as usize]
        })
        .collect::<Vec<_>>();
    let dimensions = tensors
        .iter()
        .map(|(_, shape)| shape.iter().rev().copied().collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let inputs = tensors
        .iter()
        .zip(&data)
        .zip(&dimensions)
        .zip(&types)
        .map(
            |((((name, _), data), dimensions), &ggml_type)| oi_kit_inference_gguf::TensorInput {
                name,
                dimensions,
                ggml_type,
                data,
            },
        )
        .collect::<Vec<_>>();
    let mut bytes = std::io::Cursor::new(Vec::new());
    Writer::default()
        .write(&mut bytes, &metadata, &inputs)
        .unwrap();
    let mut bytes = bytes.into_inner();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("model.gguf");
    std::fs::write(&path, &bytes).unwrap();
    let reader = oi_kit_inference_gguf::Reader::new(std::io::Cursor::new(&bytes)).unwrap();
    let offset = reader
        .tensors()
        .iter()
        .map(|t| t.data_offset)
        .min()
        .unwrap() as usize;
    let file_len = bytes.len() as u64;
    bytes.truncate(offset);
    let metadata = ArtifactMetadata {
        provenance: provenance(),
        checkpoint: CheckpointMetadata::Gguf {
            headers: vec![GgufHeader {
                member: "model.gguf".into(),
                bytes,
                file_len,
            }],
            companions: Vec::new(),
        },
        sidecars: BTreeMap::new(),
    };
    (root, path, metadata)
}

#[test]
fn qwen4_gguf_targets_admit_an_embedded_head_without_drafting() {
    let request = NormalizedLoadRequest::default();
    let inspect = |head| {
        let (root, path, metadata) = qwen4_gguf_fixture(head);
        let local =
            oi_kit_inference_architectures::inspect_model(&path, &request, &Qwen4Mechanisms, MEDIA);
        let remote = inspect_model_metadata(&metadata, &request, &Qwen4Mechanisms, MEDIA);
        (root, local, remote)
    };
    let (_plain_root, plain, _) = inspect(Qwen4Head::None);
    assert!(plain.report().is_loadable(), "{:?}", plain.report().issues);
    let (_root, embedded, remote) = inspect(Qwen4Head::Embedded);
    assert!(
        embedded.report().is_loadable(),
        "{:?}",
        embedded.report().issues
    );
    // With drafting off the head is not part of the target.
    assert_eq!(
        embedded.report().resources.materialized_parameter_bytes,
        plain.report().resources.materialized_parameter_bytes
    );
    // Supplied headers alone admit the same target.
    assert!(
        remote.report().is_compatible(),
        "{:?}",
        remote.report().issues
    );
    assert_eq!(
        remote.report().resources.materialized_parameter_bytes,
        embedded.report().resources.materialized_parameter_bytes
    );
    let (_head_root, head, _) = inspect(Qwen4Head::Only);
    assert!(!head.report().is_loadable());
    assert!(
        head.report()
            .issues
            .iter()
            .any(|issue| format!("{issue:?}").contains("prediction source of a target")),
        "{:?}",
        head.report().issues
    );
}

#[test]
fn qwen4_gguf_head_only_files_declare_the_released_equations() {
    use oi_kit_inference_gguf::MetadataValue as V;
    let (_plain_root, plain, _) = qwen4_gguf_fixture(Qwen4Head::None);
    for (key, value, refusal) in [
        ("expert_gating_func", V::Uint32(2), "softmax gating"),
        ("attention.causal", V::Bool(false), "attention is causal"),
        (
            "rope.scaling.type",
            V::String("yarn".into()),
            "rotary scaling",
        ),
    ] {
        let (_head_root, head, _) = qwen4_gguf_fixture_with(Qwen4Head::Only, [(key, value)]);
        let outcome = oi_kit_inference_architectures::inspect_model(
            &plain,
            &embedded_drafting(1).with_prediction_source(&head),
            &Qwen4Mechanisms,
            MEDIA,
        );
        let issues = format!("{:?}", outcome.report().issues);
        assert!(
            !outcome.report().is_loadable(),
            "head-only file with {key} admitted"
        );
        assert!(issues.contains(refusal), "{issues}");
    }
}

#[test]
fn qwen4_gguf_head_only_files_admit_a_quantized_fused_projection() {
    use oi_kit_inference_gguf::GgmlType;
    // A head-only file is read without backend selection: Q4_K keeps native
    // blocks, Q4_0 becomes packed weights with scale and bias companions.
    for (hidden, projection) in [(256, GgmlType::Q4K), (32, GgmlType::Q4_0)] {
        let (_plain_root, plain, _) =
            qwen4_gguf_fixture_of(Qwen4Head::None, [], hidden, projection);
        let (_head_root, head, _) = qwen4_gguf_fixture_of(Qwen4Head::Only, [], hidden, projection);
        let outcome = oi_kit_inference_architectures::inspect_model(
            &plain,
            &embedded_drafting(1).with_prediction_source(&head),
            &Qwen4Mechanisms,
            MEDIA,
        );
        assert!(
            outcome.report().is_loadable(),
            "{projection:?}: {:?}",
            outcome.report().issues
        );
    }
}

fn embedded_drafting(tokens: usize) -> NormalizedLoadRequest {
    NormalizedLoadRequest::default().with_drafting(DraftingLoadRequest::embedded(tokens).unwrap())
}

#[test]
fn qwen4_gguf_prediction_heads_resolve_embedded_or_from_a_head_only_file() {
    let (_plain_root, plain, _) = qwen4_gguf_fixture(Qwen4Head::None);
    let (_embedded_root, embedded, _) = qwen4_gguf_fixture(Qwen4Head::Embedded);
    let (_head_root, head, _) = qwen4_gguf_fixture(Qwen4Head::Only);
    let inspect = |path: &std::path::Path, request: &NormalizedLoadRequest| {
        oi_kit_inference_architectures::inspect_model(path, request, &Qwen4Mechanisms, MEDIA)
    };
    let issues = |outcome: &ModelInspectionOutcome| format!("{:?}", outcome.report().issues);
    let capacity = |outcome: &ModelInspectionOutcome| {
        *outcome
            .report()
            .resources
            .embedded_draft_capacity
            .value()
            .unwrap()
    };
    // Inspection without drafting reports the capacity drafting admits.
    let request = NormalizedLoadRequest::default();
    assert_eq!(capacity(&inspect(&plain, &request)), 0);
    let admitted = capacity(&inspect(&embedded, &request));
    assert!(admitted > 0, "embedded head reported no draft capacity");
    // It also reports the head's physical depth.
    assert_eq!(
        inspect(&embedded, &request)
            .report()
            .resources
            .embedded_draft_layers
            .value(),
        Some(&1)
    );
    let outcome = inspect(&embedded, &embedded_drafting(admitted));
    assert!(outcome.report().is_loadable(), "{}", issues(&outcome));
    assert!(!inspect(&embedded, &embedded_drafting(admitted + 1))
        .report()
        .is_loadable());
    // The embedded head is the target file's own prediction source.
    let outcome = inspect(&embedded, &embedded_drafting(1));
    assert!(outcome.report().is_loadable(), "{}", issues(&outcome));
    // A head-only file is named as the prediction source of a plain target.
    let outcome = inspect(&plain, &embedded_drafting(1).with_prediction_source(&head));
    assert!(outcome.report().is_loadable(), "{}", issues(&outcome));
    // A plain target without a named source has no head.
    let outcome = inspect(&plain, &embedded_drafting(1));
    assert!(!outcome.report().is_loadable());
    assert!(
        issues(&outcome).contains("prediction"),
        "{}",
        issues(&outcome)
    );
    // A complete file is not a head-only prediction source.
    let outcome = inspect(
        &plain,
        &embedded_drafting(1).with_prediction_source(&embedded),
    );
    assert!(!outcome.report().is_loadable());
    assert!(
        issues(&outcome).contains("head-only"),
        "{}",
        issues(&outcome)
    );
}

/// A small qwen4_exp SafeTensors configuration, the geometry of
/// `qwen4_gguf_fixture`, with a prediction head of `layers` layers.
fn qwen4_safetensors_config(layers: usize) -> serde_json::Value {
    let rope = serde_json::json!({
        "rope_type": "default",
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.5,
        "mrope_interleaved": true,
        "mrope_section": [2, 1, 1]
    });
    let mtp = serde_json::json!({
        "hybrid": true,
        "num_hidden_layers": layers,
        "layer_types": vec!["full_attention"; layers],
        "mtp_use_hidden_state_from_layer": null,
        "rope_theta": 10000000
    });
    let mut text = serde_json::json!({
        "model_type": "qwen4_exp_text",
        "attention_bias": false,
        "hidden_act": "silu",
        "hidden_size": 16,
        "vocab_size": 32,
        "bos_token_id": 31,
        "eos_token_id": 31,
        "tie_word_embeddings": false,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "full_attention_interval": 4,
        "hc_count": 2,
        "hc_lowrank": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "output_gate_type": "sigmoid",
        "indexer_n_heads": 1,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 16,
        "indexer_budget": 8,
        "indexer_compress_ratio": 4,
        "linear_conv_kernel_dim": 4,
        "linear_num_key_heads": 1,
        "linear_key_head_dim": 8,
        "linear_num_value_heads": 2,
        "linear_value_head_dim": 8,
    });
    let routing = serde_json::json!({
        "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 8,
            "shared_expert_intermediate_size": 8,
            "partial_rotary_factor": 0.5,
            "rope_parameters": rope,
            "ple_layer_ids": [2],
            "ple_embed_dim": 4,
            "ple_conv_kernel_size": 4,
            "heads_per_ngram": 2,
            "ngram_size": 3,
            "ngram_vocab_size_base": 37,
            "make_ngram_vocab_size_divisible_by": 4,
            "split_ngram_parts": 1,
            "mtp_num_hidden_layers": layers,
            "mtp_use_dedicated_embeddings": false,
            "mtp": mtp
    });
    text.as_object_mut()
        .unwrap()
        .extend(routing.as_object().unwrap().clone());
    serde_json::json!({
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "language_model_only": true,
        "tie_word_embeddings": false,
        "image_token_id": 30,
        "video_token_id": 29,
        "vision_start_token_id": 28,
        "vision_end_token_id": 27,
        "text_config": text
    })
}

/// `qwen4_safetensors_config` with zero payloads: the headers of its
/// checkpoint plan, with the lexical table's integer controls as I64 and its
/// one row shard, which the plan does not enumerate.
fn qwen4_safetensors_fixture(layers: usize) -> tempfile::TempDir {
    qwen4_safetensors_with_config(qwen4_safetensors_config(layers))
}

fn qwen4_safetensors_with_config(config: serde_json::Value) -> tempfile::TempDir {
    use std::io::{Read, Write};
    let (root, _) = safetensors_fixture_with_config(false, config);
    let path = root.path().join("model.safetensors");
    let mut input = std::fs::File::open(&path).unwrap();
    let mut length = [0; 8];
    input.read_exact(&mut length).unwrap();
    let header: BTreeMap<String, serde_json::Value> =
        serde_json::from_reader(input.take(u64::from_le_bytes(length))).unwrap();
    let table = "model.layers.1.ple.ple_embedding";
    let mut tensors: BTreeMap<String, (&str, Vec<u64>)> = header
        .into_iter()
        .filter(|(name, _)| name != "__metadata__")
        .map(|(name, entry)| {
            let shape = serde_json::from_value(entry["shape"].clone()).unwrap();
            let dtype = if name.starts_with(table) {
                "I64"
            } else {
                "F32"
            };
            (name, (dtype, shape))
        })
        .collect();
    tensors.insert(
        format!("{table}.ngram_embedding.shard_0.weight"),
        ("F32", vec![36, 1]),
    );
    let mut header = serde_json::Map::new();
    let mut offset = 0u64;
    for (name, (dtype, shape)) in &tensors {
        let size = shape.iter().product::<u64>() * if *dtype == "I64" { 8 } else { 4 };
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}),
        );
        offset += size;
    }
    let json = serde_json::to_vec(&header).unwrap();
    let mut file = (json.len() as u64).to_le_bytes().to_vec();
    file.extend(json);
    let mut output = std::fs::File::create(&path).unwrap();
    output.write_all(&file).unwrap();
    output.set_len(file.len() as u64 + offset).unwrap();
    root
}

#[test]
fn qwen4_prediction_heads_reuse_only_a_single_layer() {
    let issues = |outcome: &ModelInspectionOutcome| format!("{:?}", outcome.report().issues);
    for (layers, capacity) in [(1, 3), (2, 2)] {
        let root = qwen4_safetensors_fixture(layers);
        let inspect = |tokens| {
            oi_kit_inference_architectures::inspect_model(
                root.path(),
                &embedded_drafting(tokens),
                &Qwen4Mechanisms,
                MEDIA,
            )
        };
        let outcome = inspect(capacity);
        assert!(
            outcome.report().is_loadable(),
            "{layers} layers: {}",
            issues(&outcome)
        );
        let outcome = inspect(capacity + 1);
        assert!(
            !outcome.report().is_loadable(),
            "{layers} layers admitted {} drafts",
            capacity + 1
        );
        assert!(
            issues(&outcome).contains(&format!("exceeds architecture capacity {capacity}")),
            "{}",
            issues(&outcome)
        );
        // Inspection without drafting reports the head's depth and the
        // capacity that drafting admits.
        let outcome = oi_kit_inference_architectures::inspect_model(
            root.path(),
            &NormalizedLoadRequest::default(),
            &Qwen4Mechanisms,
            MEDIA,
        );
        let resources = &outcome.report().resources;
        assert_eq!(resources.embedded_draft_layers.value(), Some(&layers));
        assert_eq!(resources.embedded_draft_capacity.value(), Some(&capacity));
    }
}

#[test]
fn qwen4_gguf_prediction_heads_draft_up_to_three_tokens_with_one_layer() {
    let (_plain_root, plain, _) = qwen4_gguf_fixture(Qwen4Head::None);
    let (_embedded_root, embedded, _) = qwen4_gguf_fixture(Qwen4Head::Embedded);
    let (_head_root, head, _) = qwen4_gguf_fixture(Qwen4Head::Only);
    let inspect = |path: &std::path::Path, request: &NormalizedLoadRequest| {
        oi_kit_inference_architectures::inspect_model(path, request, &Qwen4Mechanisms, MEDIA)
    };
    let issues = |outcome: &ModelInspectionOutcome| format!("{:?}", outcome.report().issues);
    for tokens in [2, 3] {
        let outcome = inspect(&embedded, &embedded_drafting(tokens));
        assert!(outcome.report().is_loadable(), "{}", issues(&outcome));
        let outcome = inspect(
            &plain,
            &embedded_drafting(tokens).with_prediction_source(&head),
        );
        assert!(outcome.report().is_loadable(), "{}", issues(&outcome));
    }
    let outcome = inspect(&embedded, &embedded_drafting(4));
    assert!(!outcome.report().is_loadable());
    assert!(
        issues(&outcome).contains("exceeds architecture capacity 3"),
        "{}",
        issues(&outcome)
    );
    let outcome = inspect(&embedded, &NormalizedLoadRequest::default());
    assert_eq!(
        outcome.report().resources.embedded_draft_layers.value(),
        Some(&1)
    );
    assert_eq!(
        outcome.report().resources.embedded_draft_capacity.value(),
        Some(&3)
    );
}
