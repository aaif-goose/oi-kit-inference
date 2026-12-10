//! Exact source declarations for the packed token lookup and vocabulary projection.

use super::{layout, CheckpointError, Config, Text};
use oi_kit_inference_checkpoint::{
    recipe::{DerivedWeightRecipe as Recipe, RecipeDtype},
    schema::{SafetensorsTensorConstraint, StoredDtypeConstraint, TensorRole},
    store::TensorSelection,
    validation::SafetensorsCatalog,
    AffineQuantization, StoredDtype, WeightQuantization,
};

const EMBEDDING: &str = "model.llm.embed.weight";
const READOUT: &str = "model.llm.unembed.weight";

#[derive(Debug, Clone)]
pub(super) struct PackedVocabularyMatrix {
    module: &'static str,
    format: AffineQuantization,
}

impl PackedVocabularyMatrix {
    fn keys(&self) -> [String; 3] {
        ["weight", "scales", "biases"].map(|slot| format!("{}.{slot}", self.module))
    }

    fn constraints(
        &self,
        rows: usize,
        columns: usize,
    ) -> Result<[SafetensorsTensorConstraint; 3], CheckpointError> {
        let geometry = WeightQuantization::Affine(self.format)
            .packed_word_geometry(columns)
            .map_err(|error| layout(error.to_string()))?;
        let widths = [
            geometry.word_columns(),
            geometry.group_columns(),
            geometry.group_columns(),
        ];
        let dtypes = [StoredDtype::U32, StoredDtype::BF16, StoredDtype::BF16];
        let mut keys = self.keys().into_iter();
        let mut dtypes = dtypes.into_iter();
        Ok(widths.map(|width| {
            let mut constraint = SafetensorsTensorConstraint::required(
                keys.next().expect("each affine slot has a name"),
                [rows, width],
                StoredDtypeConstraint::Exact(dtypes.next().expect("each affine slot has a dtype")),
            );
            constraint.role = TensorRole::RecipeInput;
            constraint
        }))
    }

    fn recipe(&self) -> Recipe {
        Recipe::Cast {
            dtype: RecipeDtype::BF16,
            input: Box::new(Recipe::DecodeAffine {
                format: self.format,
                operands: Box::new(
                    self.keys()
                        .map(|name| Recipe::source(name, TensorSelection::Full)),
                ),
            }),
        }
    }
}

impl Config {
    pub(crate) fn resolve_packed_vocabulary(
        &mut self,
        catalog: &impl SafetensorsCatalog,
    ) -> Result<(), CheckpointError> {
        let mut packed = std::collections::BTreeMap::new();
        for (target, aliases) in [
            (
                EMBEDDING,
                ["model.language_model.embed_tokens", "model.embed"].as_slice(),
            ),
            (READOUT, ["lm_head"].as_slice()),
        ] {
            for &module in aliases {
                let key = format!("{module}.weight");
                let Ok(weight) = catalog.metadata(&key) else {
                    continue;
                };
                if weight.stored_dtype != StoredDtype::U32 {
                    continue;
                }
                if catalog.metadata(target).is_ok() || packed.contains_key(target) {
                    return Err(layout(format!(
                        "ambiguous packed vocabulary tensor {target}"
                    )));
                }
                let quantization = self
                    .quantization
                    .as_ref()
                    .ok_or_else(|| layout(format!("missing MLX quantization for {module}")))?;
                let format = serde_json::from_value(
                    quantization.get(module).unwrap_or(quantization).clone(),
                )?;
                let matrix = PackedVocabularyMatrix { module, format };
                matrix.constraints(self.text_config.vocab_size, self.text_config.hidden_size)?;
                packed.insert(target.to_owned(), matrix);
            }
        }
        self.text_config.packed_vocabulary = packed;
        Ok(())
    }
}

impl Text {
    pub(super) fn apply_packed_vocabulary_schema(
        &self,
        tensors: &mut Vec<SafetensorsTensorConstraint>,
    ) -> Result<(), CheckpointError> {
        tensors.retain(|constraint| !self.packed_vocabulary.contains_key(&constraint.key));
        for matrix in self.packed_vocabulary.values() {
            tensors.extend(matrix.constraints(self.vocab_size, self.hidden_size)?);
        }
        Ok(())
    }

    pub(super) fn packed_vocabulary_names(&self) -> impl Iterator<Item = &str> {
        self.packed_vocabulary.keys().map(String::as_str)
    }

    pub(super) fn packed_vocabulary_recipe(&self, name: &str) -> Option<Recipe> {
        self.packed_vocabulary
            .get(name)
            .map(PackedVocabularyMatrix::recipe)
    }
}

pub(super) fn is_packed_vocabulary_source(name: &str) -> bool {
    name.starts_with("model.language_model.embed_tokens.")
        || name.starts_with("model.embed.")
        || name.starts_with("lm_head.")
}
