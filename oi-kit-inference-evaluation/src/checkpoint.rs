//! Adapter from checkpoint-probe artifacts to general parity observations.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use oi_kit_inference_core::{
    ObservationSelector, ObservationSet, ObservationValue, TensorObservation, TensorObservationData,
};
use safetensors::{tensor::SafeTensors, Dtype};
use serde::{Deserialize, Serialize};

use crate::{
    compare_observations, LogitTolerance, NumericTolerance, ObservationParity, ParityComparison,
    ParityPolicy, ParityReport, ParityRule,
};

const ACTIVATION_PREFIX: &str = "activations.";

/// SafeTensors name for one decoder-visit output. Invocation zero is prefill.
pub fn checkpoint_activation_key(invocation: usize, logical_visit: usize) -> String {
    format!("{ACTIVATION_PREFIX}{invocation}.{logical_visit}")
}

type VisitActivations = BTreeMap<(usize, usize), ObservationValue>;

/// First different activation within one prefill or cached-decode invocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActivationDivergence {
    /// Zero for prefill, one for the first cached-decode step.
    pub invocation: usize,
    /// Execution-order visit, including repeated visits to the same weights.
    pub logical_visit: usize,
    /// Comparison metrics or the reason the tensors could not be compared.
    pub comparison: ObservationParity,
}

/// Configuration for text-checkpoint logit parity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CheckpointParityOptions {
    /// Accepted vocabulary-logit differences.
    pub logits: LogitTolerance,
}

impl Default for CheckpointParityOptions {
    fn default() -> Self {
        Self {
            logits: LogitTolerance {
                relative_l2_max: 0.02,
                cosine_similarity_min: 0.999,
                top_k: 5,
                top_k_overlap_min: 4,
                require_unambiguous_argmax_match: true,
                argmax_margin_min: 0.0,
            },
        }
    }
}

/// Compares host-materialized vocabulary rows with the shared checkpoint profile.
pub fn compare_checkpoint_logit_rows(
    actual: Vec<f32>,
    reference: Vec<f32>,
    rows: usize,
    vocabulary: usize,
) -> Result<ParityReport, CheckpointParityError> {
    let observations = |values| -> Result<ObservationSet, CheckpointParityError> {
        let mut set = ObservationSet::new();
        set.insert(
            "logits",
            ObservationValue::Tensor(TensorObservation::new(
                vec![rows, vocabulary],
                TensorObservationData::F32(values),
            )?),
        )?;
        Ok(set)
    };
    Ok(compare_observations(
        &observations(actual)?,
        &observations(reference)?,
        &ParityPolicy {
            default: ParityComparison::Logits {
                tolerance: CheckpointParityOptions::default().logits,
            },
            rules: vec![],
            require_same_paths: true,
        },
    )?)
}

/// General parity report plus source artifact identities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointParityReport {
    /// Report schema version.
    pub format_version: u32,
    /// Stable evaluation kind.
    pub kind: String,
    /// Whether every identity and tensor comparison passed.
    pub passed: bool,
    /// Actual backend artifact report.
    pub actual: PathBuf,
    /// Reference artifact report.
    pub reference: PathBuf,
    /// Shared observation parity result.
    pub parity: ParityReport,
    /// First exact activation divergence per invocation. Absent without traces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_activation_divergences: Option<Vec<ActivationDivergence>>,
}

/// Compares two checkpoint-probe report/tensor pairs using general parity.
pub fn compare_checkpoint_artifacts(
    actual: impl AsRef<Path>,
    reference: impl AsRef<Path>,
    options: CheckpointParityOptions,
) -> Result<CheckpointParityReport, CheckpointParityError> {
    let actual = actual.as_ref();
    let reference = reference.as_ref();
    let observed = read_checkpoint_observations(actual)?;
    let expected = read_checkpoint_observations(reference)?;
    if same_file::is_same_file(&observed.tensor_path, &expected.tensor_path)? {
        return Err(CheckpointParityError::InvalidArtifact {
            path: expected.tensor_path,
            message: "actual and reference reports use the same tensor file".into(),
        });
    }
    let policy = ParityPolicy {
        default: ParityComparison::Exact,
        rules: vec![ParityRule {
            selector: ObservationSelector::Prefix("logits".into()),
            comparison: ParityComparison::Logits {
                tolerance: options.logits,
            },
        }],
        require_same_paths: true,
    };
    let parity = crate::parity::compare_with_choices(
        &observed.observations,
        &expected.observations,
        &policy,
        &|path, row, rows| {
            let prediction = match path {
                "logits.prefill.logits" if row + 1 == rows => 0,
                "logits.decode.logits" => row + 1,
                _ => return (None, None),
            };
            (observed.choice(prediction), expected.choice(prediction))
        },
    )?;
    let first_activation_divergences =
        compare_activations(observed.activations, expected.activations)?;
    Ok(CheckpointParityReport {
        format_version: 1,
        kind: "checkpoint_parity".into(),
        passed: parity.passed,
        actual: actual.into(),
        reference: reference.into(),
        parity,
        first_activation_divergences,
    })
}

fn compare_activations(
    actual: VisitActivations,
    reference: VisitActivations,
) -> Result<Option<Vec<ActivationDivergence>>, CheckpointParityError> {
    if actual.is_empty() && reference.is_empty() {
        return Ok(None);
    }
    if !actual.keys().eq(reference.keys()) {
        return Err(CheckpointParityError::ActivationCoverage);
    }
    let mut first: Vec<ActivationDivergence> = Vec::new();
    let comparison = ParityComparison::Numeric {
        tolerance: NumericTolerance {
            cosine_similarity_min: -1.0,
            ..NumericTolerance::exact()
        },
    };
    for ((invocation, logical_visit), expected) in reference {
        if first
            .last()
            .is_some_and(|point| point.invocation == invocation)
        {
            continue;
        }
        let path = checkpoint_activation_key(invocation, logical_visit);
        let result = crate::parity::compare_value(
            &path,
            &actual[&(invocation, logical_visit)],
            &expected,
            &comparison,
            &|_, _, _| (None, None),
        )?;
        if !result.passed {
            first.push(ActivationDivergence {
                invocation,
                logical_visit,
                comparison: result,
            });
        }
    }
    Ok(Some(first))
}

// Parse the identity fields directly. Deserializing into a JSON value first
// would silently keep the last occurrence of a repeated field.
#[derive(Default)]
struct Object<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Object<T> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        // Derived struct deserializers also accept positional sequences.
        struct Named<T>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>> serde::de::Visitor<'de> for Named<T> {
            type Value = Object<T>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object with named fields")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                map: A,
            ) -> Result<Self::Value, A::Error> {
                T::deserialize(serde::de::value::MapAccessDeserializer::new(map)).map(Object)
            }
        }
        d.deserialize_map(Named(std::marker::PhantomData))
    }
}

#[derive(Deserialize)]
struct ArtifactReport {
    input: Object<ArtifactInput>,
    output: Object<ArtifactOutput>,
    #[serde(default)]
    reference: Object<ReferenceMetadata>,
}

#[derive(Deserialize)]
struct ArtifactInput {
    token_ids: Vec<u32>,
    #[serde(default, deserialize_with = "present")]
    token_count: Option<usize>,
}

#[derive(Deserialize)]
struct ArtifactOutput {
    tensor_file: PathBuf,
    fed_token_ids: Vec<u32>,
    #[serde(default, deserialize_with = "present")]
    greedy_token_ids: Option<Vec<u32>>,
    #[serde(default, deserialize_with = "unique_map")]
    tensors: BTreeMap<String, Object<TensorDeclaration>>,
}

#[derive(Default, Deserialize)]
struct ReferenceMetadata {
    #[serde(default, deserialize_with = "present")]
    greedy_token_ids: Option<Vec<u32>>,
}

fn present<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    d: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(d).map(Some)
}

#[derive(Deserialize)]
struct TensorDeclaration {
    dtype: Dtype,
    shape: Vec<usize>,
}

fn unique_map<'de, D: serde::Deserializer<'de>, V: Deserialize<'de>>(
    d: D,
) -> Result<BTreeMap<String, V>, D::Error> {
    struct Declarations<V>(std::marker::PhantomData<V>);
    impl<'de, V: Deserialize<'de>> serde::de::Visitor<'de> for Declarations<V> {
        type Value = BTreeMap<String, V>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("distinct tensor names and metadata keys")
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut entries = BTreeMap::new();
            while let Some(name) = map.next_key::<String>()? {
                if entries.contains_key(&name) {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate tensor or metadata key {name:?}"
                    )));
                }
                entries.insert(name, map.next_value()?);
            }
            Ok(entries)
        }
    }
    d.deserialize_map(Declarations(std::marker::PhantomData))
}

#[derive(Deserialize)]
#[serde(transparent)]
struct HeaderFields {
    #[serde(deserialize_with = "unique_map")]
    _fields: BTreeMap<String, serde::de::IgnoredAny>,
}

fn checked_tensors(bytes: &[u8]) -> Result<SafeTensors<'_>, CheckpointParityError> {
    // Let SafeTensors bound the header and validate the offsets and payload.
    // Its decoded map cannot expose repeated names in the original JSON.
    let tensors = SafeTensors::deserialize(bytes)?;
    let size = u64::from_le_bytes(bytes[..8].try_into().expect("validated header length"));
    let mut header = serde_json::Deserializer::from_slice(&bytes[8..8 + size as usize]);
    unique_map::<_, Option<HeaderFields>>(&mut header)?;
    header.end()?;
    Ok(tensors)
}

struct CheckpointObservations {
    observations: ObservationSet,
    activations: VisitActivations,
    tensor_path: PathBuf,
    greedy: Option<Vec<i64>>,
}

impl CheckpointObservations {
    fn choice(&self, prediction: usize) -> Option<usize> {
        self.greedy.as_ref().map(|ids| ids[prediction] as usize)
    }
}

fn read_checkpoint_observations(
    path: &Path,
) -> Result<CheckpointObservations, CheckpointParityError> {
    let Object(ArtifactReport {
        input: Object(prompt),
        output: Object(output),
        reference: Object(reference),
    }) = serde_json::from_slice(&fs::read(path)?)?;
    let ids = |values: Vec<u32>| values.into_iter().map(i64::from).collect::<Vec<_>>();
    let input = ids(prompt.token_ids);
    let fed = ids(output.fed_token_ids);
    let tensor_path = resolve_tensor_path(path, &output.tensor_file)?;
    let bytes = fs::read(&tensor_path)?;
    let tensors = checked_tensors(&bytes)?;
    let invalid = |message: String| CheckpointParityError::InvalidArtifact {
        path: tensor_path.clone(),
        message,
    };
    if prompt.token_count.is_some_and(|count| count != input.len()) {
        return Err(invalid(
            "input.token_count differs from the prompt length".into(),
        ));
    }
    for (name, Object(declared)) in output.tensors {
        let tensor = tensors.tensor(&name)?;
        if declared.shape != tensor.shape() || declared.dtype != tensor.dtype() {
            return Err(invalid(format!(
                "invalid shape or dtype declaration for {name}"
            )));
        }
    }
    let names = tensors.names();
    for (name, reported) in [("input.token_ids", &input), ("output.fed_token_ids", &fed)] {
        if names.contains(&name) && tensor_ids(&tensors, name, &tensor_path)? != *reported {
            return Err(invalid(format!("{name} differs from the JSON report")));
        }
    }
    let mut greedy = names
        .contains(&"output.greedy_token_ids")
        .then(|| tensor_ids(&tensors, "output.greedy_token_ids", &tensor_path))
        .transpose()?;
    for reported in [output.greedy_token_ids, reference.greedy_token_ids]
        .into_iter()
        .flatten()
        .map(ids)
    {
        if greedy.as_ref().is_some_and(|ids| *ids != reported) {
            return Err(invalid("conflicting greedy token IDs".into()));
        }
        greedy = Some(reported);
    }

    let prompt_len = input.len();
    let steps = fed.len();
    let mut observations = ObservationSet::new();
    observations.insert(
        "input.token_ids",
        ObservationValue::Tensor(TensorObservation::new(
            vec![input.len()],
            TensorObservationData::I64(input),
        )?),
    )?;
    observations.insert(
        "output.fed_token_ids",
        ObservationValue::Tensor(TensorObservation::new(
            vec![fed.len()],
            TensorObservationData::I64(fed),
        )?),
    )?;
    let read_f32 = |name: &str| -> Result<TensorObservation, CheckpointParityError> {
        let tensor = tensors.tensor(name)?;
        if tensor.dtype() != Dtype::F32 {
            return Err(CheckpointParityError::InvalidArtifact {
                path: tensor_path.clone(),
                message: format!("tensor {name:?} must be F32, got {:?}", tensor.dtype()),
            });
        }
        let (chunks, remainder) = tensor.data().as_chunks::<4>();
        if !remainder.is_empty() {
            return Err(CheckpointParityError::InvalidArtifact {
                path: tensor_path.clone(),
                message: format!("tensor {name:?} has a partial F32 value"),
            });
        }
        let values = chunks
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        Ok(TensorObservation::new(
            tensor.shape().to_vec(),
            TensorObservationData::F32(values),
        )?)
    };
    let prefill = read_f32("prefill.logits")?;
    let decode = read_f32("decode.logits")?;
    // Text references can retain every prompt row. The last one predicts
    // the first greedy token, followed by one prediction per cache feed.
    let width = match prefill.shape() {
        [rows, width] if *width > 0 && *rows > 0 && (*rows == 1 || *rows == prompt_len) => *width,
        shape => return Err(invalid(format!("invalid prefill.logits shape {shape:?}"))),
    };
    if decode.shape() != [steps, width] {
        return Err(invalid(format!(
            "expected decode.logits shape [{steps}, {width}], got {:?}",
            decode.shape()
        )));
    }
    if let Some(ids) = &greedy {
        let (TensorObservationData::F32(first), TensorObservationData::F32(rest)) =
            (prefill.data(), decode.data())
        else {
            unreachable!("read_f32 always returns F32")
        };
        if ids.len() != steps + 1 {
            return Err(invalid("expected one greedy ID per prediction".into()));
        }
        let rows = std::iter::once(&first[first.len() - width..]).chain(rest.chunks_exact(width));
        for (index, (id, row)) in ids.iter().copied().zip(rows).enumerate() {
            let score = usize::try_from(id).ok().and_then(|i| row.get(i));
            if !score.is_some_and(|score| row.iter().all(|value| value <= score)) {
                return Err(invalid(format!(
                    "invalid greedy token {id} at prediction {index}"
                )));
            }
        }
    }
    observations.insert("logits.prefill.logits", ObservationValue::Tensor(prefill))?;
    observations.insert("logits.decode.logits", ObservationValue::Tensor(decode))?;
    let mut activations = BTreeMap::new();
    for name in names {
        let Some(coordinates) = name.strip_prefix(ACTIVATION_PREFIX) else {
            continue;
        };
        let invalid = || CheckpointParityError::InvalidArtifact {
            path: tensor_path.clone(),
            message: format!("invalid activation coordinates in {name:?}"),
        };
        let (invocation, visit) = coordinates.split_once('.').ok_or_else(invalid)?;
        let invocation = invocation.parse::<usize>().map_err(|_| invalid())?;
        let visit = visit.parse::<usize>().map_err(|_| invalid())?;
        if *name != checkpoint_activation_key(invocation, visit) {
            return Err(invalid());
        }
        activations.insert(
            (invocation, visit),
            ObservationValue::Tensor(read_f32(name)?),
        );
    }
    Ok(CheckpointObservations {
        observations,
        activations,
        tensor_path,
        greedy,
    })
}

fn tensor_ids(
    tensors: &SafeTensors<'_>,
    name: &str,
    path: &Path,
) -> Result<Vec<i64>, CheckpointParityError> {
    let tensor = tensors.tensor(name)?;
    let invalid = || CheckpointParityError::InvalidArtifact {
        path: path.into(),
        message: format!("{name} must be a one-dimensional integer token array"),
    };
    if tensor.shape().len() != 1 {
        return Err(invalid());
    }
    let data = tensor.data();
    Ok(match tensor.dtype() {
        Dtype::U32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i64::from(u32::from_le_bytes(*b)))
            .collect(),
        Dtype::I32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i64::from(i32::from_le_bytes(*b)))
            .collect(),
        Dtype::I64 => data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect(),
        _ => return Err(invalid()),
    })
}

fn resolve_tensor_path(report: &Path, tensor: &Path) -> Result<PathBuf, CheckpointParityError> {
    let resolved = report
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(tensor);
    // A legacy prefix may name two payloads. Never substitute the sibling
    // for a missing declared path, even if their basenames match.
    let sibling = report.with_extension("safetensors");
    if tensor.is_relative()
        && tensor.components().count() > 1
        && tensor.file_name() == sibling.file_name()
        && sibling.try_exists()?
        && !same_file::is_same_file(&resolved, &sibling)?
    {
        return Err(CheckpointParityError::InvalidArtifact {
            path: report.into(),
            message: format!("ambiguous tensor path {}", tensor.display()),
        });
    }
    Ok(resolved)
}

/// Invalid checkpoint evidence or parity policy.
#[derive(Debug, thiserror::Error)]
pub enum CheckpointParityError {
    /// The two traces contain different invocations or logical visits.
    #[error("checkpoint activation traces have different invocation or logical visit coverage")]
    ActivationCoverage,
    /// Artifact I/O failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// Artifact JSON is invalid.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// SafeTensors data is invalid or incomplete.
    #[error(transparent)]
    SafeTensors(#[from] safetensors::SafeTensorError),
    /// Portable observation data is invalid.
    #[error(transparent)]
    Observation(#[from] oi_kit_inference_core::ObservationError),
    /// General comparison failed before a report could be produced.
    #[error(transparent)]
    Parity(#[from] crate::ParityError),
    /// A required checkpoint artifact field is absent or malformed.
    #[error("invalid checkpoint artifact {}: {message}", path.display())]
    InvalidArtifact {
        /// Artifact containing the invalid data.
        path: PathBuf,
        /// Specific failure.
        message: String,
    },
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use safetensors::tensor::{serialize_to_file, TensorView};
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn reports_first_activation_difference_in_each_invocation() {
        let trace = |values: [f32; 4]| {
            [(0, 2), (0, 10), (1, 2), (1, 10)]
                .into_iter()
                .zip(values.map(|value| ObservationValue::Float(f64::from(value))))
                .collect()
        };
        let first = compare_activations(trace([2., 3., 1., 4.]), trace([1.; 4]))
            .unwrap()
            .unwrap();
        assert_eq!(
            first
                .iter()
                .map(|p| (p.invocation, p.logical_visit))
                .collect::<Vec<_>>(),
            [(0, 2), (1, 10)]
        );
    }

    fn artifact(
        root: &Path,
        name: &str,
        input: &[i64],
        fed: &[i64],
        prefill: &[f32],
        decode: &[f32],
    ) -> PathBuf {
        let tensors = root.join(format!("{name}.safetensors"));
        let prefill_bytes = prefill
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let decode_bytes = decode
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let mut views = BTreeMap::new();
        views.insert(
            "prefill.logits",
            TensorView::new(Dtype::F32, vec![1, prefill.len()], &prefill_bytes).unwrap(),
        );
        views.insert(
            "decode.logits",
            TensorView::new(Dtype::F32, vec![1, decode.len()], &decode_bytes).unwrap(),
        );
        serialize_to_file(views, None, &tensors).unwrap();
        let report = root.join(format!("{name}.json"));
        fs::write(
            &report,
            serde_json::to_vec(&serde_json::json!({
                "input": {"token_ids": input},
                "output": {"fed_token_ids": fed, "tensor_file": tensors},
            }))
            .unwrap(),
        )
        .unwrap();
        report
    }

    #[test]
    fn checkpoint_adapter_uses_general_identity_and_logit_parity() {
        let root = tempdir().unwrap();
        let actual = artifact(
            root.path(),
            "actual",
            &[1, 2],
            &[3],
            &[0.1, 0.8, 0.2],
            &[0.7, 0.2, 0.1],
        );
        let reference = artifact(
            root.path(),
            "reference",
            &[1, 2],
            &[3],
            &[0.1, 0.8, 0.2],
            &[0.7, 0.2, 0.1],
        );
        assert!(
            compare_checkpoint_artifacts(actual, reference, CheckpointParityOptions::default())
                .unwrap()
                .passed
        );
    }

    #[test]
    fn checkpoint_adapter_reports_token_and_numeric_failures_together() {
        let root = tempdir().unwrap();
        let actual = artifact(
            root.path(),
            "actual",
            &[1, 9],
            &[3],
            &[0.9, 0.1, 0.0],
            &[0.7, 0.2, 0.1],
        );
        let reference = artifact(
            root.path(),
            "reference",
            &[1, 2],
            &[3],
            &[0.1, 0.8, 0.2],
            &[0.7, 0.2, 0.1],
        );
        let report =
            compare_checkpoint_artifacts(actual, reference, CheckpointParityOptions::default())
                .unwrap();
        assert!(!report.passed);
        assert!(report
            .parity
            .failures
            .iter()
            .any(|failure| failure.contains("input.token_ids")));
        assert!(report
            .parity
            .failures
            .iter()
            .any(|failure| failure.contains("prefill.logits")));
    }
}
