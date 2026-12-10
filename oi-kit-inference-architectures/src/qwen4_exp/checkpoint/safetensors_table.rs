//! Header-only table contracts and deferred, bounded literal acquisition.
use super::*;
use oi_kit_inference_checkpoint::validation::{CatalogTensorMetadata, SafetensorsCatalog};
use oi_kit_inference_checkpoint::{
    recipe::RecipeCatalog, store::TensorMetadata, AffineQuantization, WeightQuantization,
};

/// One admitted injection table. Header admission needs no readable source;
/// binding pins physical metadata and provenance before acquiring any literals.
#[derive(Debug, Clone)]
pub struct SafetensorsTableSourcePlan {
    config: Config,
    layer: usize,
    heads: usize,
    width: i32,
    total: u64,
    pub(super) catalog: BTreeMap<String, CatalogTensorMetadata>,
    pub(super) shards: Vec<String>,
    shard_recipes: Vec<DerivedWeightRecipe>,
    names: [String; 3],
    pub(super) scale_name: Option<String>,
}
impl RecipeCatalog for SafetensorsTableSourcePlan {
    fn tensor_metadata(&self, key: &str) -> Result<TensorMetadata, StoreError> {
        let header = self
            .catalog
            .get(key)
            .ok_or_else(|| StoreError::UnknownTensor { key: key.into() })?;
        let scalar_bytes = match header.stored_dtype {
            StoredDtype::I64 => 8,
            StoredDtype::F32 | StoredDtype::U32 => 4,
            StoredDtype::BF16 | StoredDtype::F16 => 2,
            StoredDtype::F8E4M3 => 1,
            _ => unreachable!("admitted scalar encoding"),
        };
        let encoded_byte_len = header
            .shape
            .iter()
            .try_fold(scalar_bytes, |n: u64, &v| n.checked_mul(v as u64))
            .ok_or_else(|| StoreError::Overflow {
                context: format!("n-gram header bytes for {key}"),
            })?;
        Ok(TensorMetadata {
            name: key.into(),
            logical_shape: header.shape.clone(),
            physical_shape: header.shape.clone(),
            stored_dtype: header.stored_dtype.clone(),
            encoded_byte_len,
            backing_shard: None,
        })
    }
}

impl SafetensorsTableSourcePlan {
    /// Admits aliases, shard geometry and companion encodings from headers only.
    pub fn prepare<C: SafetensorsCatalog + ?Sized>(
        source: &C,
        config: &Config,
        layer: usize,
    ) -> Result<Self, NGramArtifactError> {
        if !config.ngram.layers.contains(&layer) {
            return Err(invalid("layer has no declared n-gram injection"));
        }
        let heads = config
            .ngram
            .order
            .checked_sub(1)
            .and_then(|n| n.checked_mul(config.ngram.heads))
            .filter(|n| *n > 0 && *n <= 4096)
            .ok_or_else(|| invalid("invalid hash head geometry"))? as usize;
        let NGramSourceLayout::Safetensors {
            shards,
            vocabulary_alignment,
            ..
        } = config.ngram.source
        else {
            return Err(invalid(
                "SafeTensors table requires its original source declaration",
            ));
        };
        if shards == 0
            || vocabulary_alignment == 0
            || config.ngram.embedding_dim <= 0
            || !(config.ngram.embedding_dim as usize).is_multiple_of(heads)
            || config.eos.is_empty()
            || config.ngram.order > 4096
        {
            return Err(invalid("invalid table configuration"));
        }
        let keys = source.keys();
        let roots: Vec<_> = [
            format!("model.language_model.layers.{layer}.ple.ple_embedding"),
            format!("language_model.model.layers.{layer}.ple.ple_embedding"),
            format!("model.layers.{layer}.ple.ple_embedding"),
            format!("layers.{layer}.ple.ple_embedding"),
        ]
        .into_iter()
        .filter(|root| keys.iter().any(|key| key.starts_with(&format!("{root}."))))
        .collect();
        if roots.len() != 1 {
            return Err(invalid(
                "expected exactly one complete table namespace alias",
            ));
        }
        let root = &roots[0];
        let dense_prefix = format!("{root}.ngram_embedding.shard_");
        let affine_prefix = format!("{root}.ngram_embedding.shards.");
        let count = |prefix: &str| keys.iter().filter(|key| key.starts_with(prefix)).count();
        let affine = count(&affine_prefix) != 0;
        if (affine
            && (count(&dense_prefix) != 0 || count(&affine_prefix) != shards.saturating_mul(3)))
            || (!affine && count(&dense_prefix) != shards)
        {
            return Err(invalid("table shard count differs from the declared split"));
        }
        let prefix = if affine { affine_prefix } else { dense_prefix };
        let width = config.ngram.embedding_dim / heads as i32;
        let mut catalog = BTreeMap::new();
        let mut shard_names = Vec::new();
        let mut shard_recipes = Vec::with_capacity(shards);
        let mut total = 0u64;
        let mut dtype = None;
        for shard in 0..shards {
            let module = format!("{prefix}{shard}");
            let name = format!("{module}.weight");
            let meta = source.metadata(&name).map_err(invalid)?;
            if meta.shape.len() != 2
                || meta.shape[0] == 0
                || dtype
                    .as_ref()
                    .is_some_and(|dtype| dtype != &meta.stored_dtype)
            {
                return Err(invalid(format!("malformed table shard {name}")));
            }
            let recipe = if affine {
                let [rows, words] = [meta.shape[0], meta.shape[1]];
                let [scales, biases] = ["scales", "biases"].map(|slot| format!("{module}.{slot}"));
                let scale = source.metadata(&scales).map_err(invalid)?;
                let bias = source.metadata(&biases).map_err(invalid)?;
                let width = width as usize;
                if meta.stored_dtype != StoredDtype::U32
                    || scale.stored_dtype != StoredDtype::BF16
                    || scale.stored_dtype != bias.stored_dtype
                    || scale.shape != bias.shape
                    || scale.shape.len() != 2
                    || scale.shape[0] != rows
                    || scale.shape[1] == 0
                    || !width.is_multiple_of(scale.shape[1])
                {
                    return Err(invalid(format!("malformed affine companions for {name}")));
                }
                let bits = words
                    .checked_mul(32)
                    .filter(|bits| bits.is_multiple_of(width))
                    .and_then(|bits| i32::try_from(bits / width).ok())
                    .ok_or_else(|| invalid("invalid affine table bit width"))?;
                let group =
                    i32::try_from(width / scale.shape[1]).map_err(|e| invalid(e.to_string()))?;
                let format =
                    AffineQuantization::new(group, bits).map_err(|e| invalid(e.to_string()))?;
                WeightQuantization::Affine(format)
                    .packed_word_geometry(width)
                    .map_err(|e| invalid(e.to_string()))?;
                shard_names.extend([scales.clone(), biases.clone()]);
                catalog.insert(scales.clone(), scale);
                catalog.insert(biases.clone(), bias);
                DerivedWeightRecipe::DecodeAffine {
                    format,
                    operands: Box::new(
                        [name.clone(), scales, biases]
                            .map(|key| DerivedWeightRecipe::source(key, TensorSelection::Full)),
                    ),
                }
            } else {
                if meta.shape[1] != width as usize
                    || !matches!(
                        meta.stored_dtype,
                        StoredDtype::BF16
                            | StoredDtype::F16
                            | StoredDtype::F32
                            | StoredDtype::F8E4M3
                    )
                {
                    return Err(invalid(format!("malformed table shard {name}")));
                }
                DerivedWeightRecipe::source(&name, TensorSelection::Full)
            };
            total = total
                .checked_add(meta.shape[0] as u64)
                .ok_or_else(|| invalid("table row count overflow"))?;
            dtype = Some(meta.stored_dtype.clone());
            catalog.insert(name.clone(), meta);
            shard_names.push(name);
            shard_recipes.push(recipe);
        }
        if total > i64::MAX as u64 || !total.is_multiple_of(vocabulary_alignment) {
            return Err(invalid("table row count differs from vocabulary alignment"));
        }
        let names = [
            format!("{root}.layer_multipliers"),
            format!("{root}.ngram_heads_vocab_sizes"),
            format!("{root}.ngram_heads_offsets"),
        ];
        for (name, count) in names
            .iter()
            .zip([config.ngram.order as usize, heads, heads])
        {
            let meta = source.metadata(name).map_err(invalid)?;
            if meta.stored_dtype != StoredDtype::I64 || meta.shape != [count] {
                return Err(invalid(format!(
                    "{name} must be a bounded exact I64 vector of length {count}"
                )));
            }
            catalog.insert(name.clone(), meta);
        }
        let scale_name = format!("{root}.ngram_embedding.weight_scale");
        let fp8 = dtype == Some(StoredDtype::F8E4M3);
        let affine_scale = affine && keys.contains(&scale_name);
        if !fp8 && !affine_scale && keys.contains(&scale_name) {
            return Err(invalid("dense table unexpectedly has an FP8 scale"));
        }
        if fp8 || affine_scale {
            let meta = source.metadata(&scale_name).map_err(invalid)?;
            if !matches!(meta.shape.as_slice(), [] | [1])
                || !matches!(
                    meta.stored_dtype,
                    StoredDtype::BF16 | StoredDtype::F16 | StoredDtype::F32
                )
            {
                return Err(invalid("table scale must be a single floating scalar"));
            }
            catalog.insert(scale_name.clone(), meta);
        }
        if affine_scale {
            // These exports quantize the unscaled rows and retain their original
            // scalar. Apply it only to the rows selected by the bounded lookup.
            let scale = DerivedWeightRecipe::Reshape {
                input: Box::new(DerivedWeightRecipe::Cast {
                    input: Box::new(DerivedWeightRecipe::source(
                        &scale_name,
                        TensorSelection::Full,
                    )),
                    dtype: oi_kit_inference_checkpoint::recipe::RecipeDtype::F32,
                }),
                shape: Vec::new(),
            };
            for recipe in &mut shard_recipes {
                *recipe = DerivedWeightRecipe::ScaleF32 {
                    weight: Box::new(recipe.clone()),
                    scale: Box::new(scale.clone()),
                };
            }
            shard_names.push(scale_name.clone());
        }
        let scale_name = fp8.then_some(scale_name);
        Ok(Self {
            config: config.clone(),
            layer,
            heads,
            width,
            total,
            catalog,
            shards: shard_names,
            shard_recipes,
            names,
            scale_name,
        })
    }
    /// Number of logical rows across the compact shard recipe.
    pub fn rows(&self) -> u64 {
        self.total
    }
    /// Width of each lookup row.
    pub fn dimensions(&self) -> i32 {
        self.width
    }
    /// Whether this table declares the independent shared E4M3 scale.
    pub fn scalar_fp8(&self) -> bool {
        self.scale_name.is_some()
    }

    pub(in crate::qwen4_exp) fn normalized(
        &self,
    ) -> Result<super::table::TableDeclaration, NGramArtifactError> {
        let scale = self
            .scale_name
            .as_ref()
            .map(|_| {
                ParameterId::new(format!(
                    "model.layers.{}.ple.ple_embedding.ngram_embedding.weight_scale",
                    self.layer
                ))
                .map_err(|e| invalid(e.to_string()))
            })
            .transpose()?;
        Ok(super::table::TableDeclaration {
            layer: self.layer,
            rows: self.total,
            dimensions: self.width,
            encoding: scale.map_or(RowEncoding::Dense, |scale| RowEncoding::ScalarE4M3 {
                scale,
            }),
            recipe: DerivedWeightRecipe::Concatenate {
                axis: 0,
                inputs: self.shard_recipes.clone(),
            },
            metadata: self
                .catalog
                .keys()
                .map(|key| Ok((key.clone(), self.tensor_metadata(key)?)))
                .collect::<Result<_, StoreError>>()?,
            provenance: BTreeMap::new(),
            literals: super::table::HashLiterals::Deferred {
                config: self.config.clone(),
                names: self.names.clone(),
                heads: self.heads,
            },
            scale_name: self.scale_name.clone(),
        })
    }
    /// Declares a logical row owner from compact admitted recipes.
    pub fn lookup_spec(
        &self,
        bank: usize,
        unit: usize,
        output_type: TensorElementType,
    ) -> Result<RowLookupSpec, NGramArtifactError> {
        self.normalized()?.lookup_spec(bank, unit, output_type)
    }
    /// Header-only row mechanism contract.
    pub fn row_descriptor(
        &self,
        bank: usize,
        unit: usize,
        output_type: TensorElementType,
        limits: oi_kit_inference_runtime::RowLookupLimits,
        policy: oi_kit_inference_core::residency::ResidencyPolicy,
    ) -> Result<oi_kit_inference_runtime::RowLookupDescriptor, NGramArtifactError> {
        self.normalized()?
            .row_descriptor(bank, unit, output_type, limits, policy)
    }
    /// Acquires bounded literals while retaining lazy compact rows.
    pub fn bind(
        &self,
        source: SharedCheckpointSource,
        bank: usize,
        unit: usize,
        output_type: TensorElementType,
    ) -> Result<PreparedNGramTable, NGramArtifactError> {
        self.normalized()?.bind(source, bank, unit, output_type)
    }
}
