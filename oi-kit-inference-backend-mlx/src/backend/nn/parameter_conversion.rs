//! Reusable parameter representations owned by one residency installation.

use oi_kit_inference_core::residency::conversion_claim::{
    conversion_retention_payload_bytes, ConversionRetentionAdmission, ConversionRetentionBudget,
    ConversionRetentionClaim, ConversionRetentionError, ConversionRetentionParameter,
    ConversionRetentionRegistry,
};
use oi_kit_inference_core::residency::ParameterConversionKind as Kind;
use oi_kit_inference_core::resources::ResourceIdentity;
use safemlx::{error::Exception, Array, Dtype, Stream};
use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
};

type CachedValue = (ConversionRetentionClaim, Arc<Array>);
type ConversionKey = (usize, Kind);
pub(crate) type InstallationConversions = BTreeMap<ConversionKey, Arc<Conversion>>;

pub(crate) struct Conversion {
    parameter: ConversionRetentionParameter,
    value: Mutex<Option<CachedValue>>,
}

fn identity(scope: &str) -> ResourceIdentity {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    ResourceIdentity {
        scope: scope.into(),
        key: NEXT.fetch_add(1, Ordering::Relaxed).to_string(),
    }
}

/// One resident unit owns its binding table. Units in one installation can
/// address the same immutable source and share its conversion and claim.
pub(crate) struct ResidentParameterConversions {
    owner: ResourceIdentity,
    entries: InstallationConversions,
    budget: ConversionRetentionBudget,
    controller: Arc<ConversionRetentionRegistry>,
}

pub(crate) struct ResidentConversionObservation {
    pub(crate) allocation: ResourceIdentity,
    pub(crate) payload_bytes: u64,
}

impl ResidentParameterConversions {
    pub(crate) fn new(
        budget: &ConversionRetentionBudget,
        controller: &Arc<ConversionRetentionRegistry>,
    ) -> Self {
        Self {
            owner: identity("mlx.parameter_materialization"),
            entries: InstallationConversions::new(),
            budget: budget.clone(),
            controller: Arc::clone(controller),
        }
    }

    pub(crate) fn owner_identity(&self) -> &ResourceIdentity {
        &self.owner
    }

    pub(crate) fn resident_conversions(
        &self,
    ) -> BTreeMap<ConversionKey, ResidentConversionObservation> {
        self.entries
            .iter()
            .filter_map(|(&key, entry)| {
                let value = entry
                    .value
                    .lock()
                    .unwrap_or_else(|error| error.into_inner());
                value.as_ref().map(|(claim, _)| {
                    (
                        key,
                        ResidentConversionObservation {
                            allocation: claim.allocation().clone(),
                            payload_bytes: claim.payload_bytes(),
                        },
                    )
                })
            })
            .collect()
    }

    pub(crate) fn register<'a>(
        &mut self,
        shared: &mut InstallationConversions,
        arrays: impl IntoIterator<Item = &'a Array>,
        kind: Kind,
        payload: impl Fn(&Array) -> Result<Option<u64>, ConversionRetentionError>,
    ) -> Result<(), ConversionRetentionError> {
        for array in arrays {
            let Some(bytes) = payload(array)? else {
                continue;
            };
            let key = (array.graph_identity(), kind);
            let entry = match shared.entry(key) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(Arc::new(Conversion {
                        parameter: self
                            .controller
                            .parameter(identity("mlx.immutable_parameter"), bytes)?,
                        value: Mutex::default(),
                    }))
                }
            };
            self.entries.insert(key, Arc::clone(entry));
        }
        Ok(())
    }

    fn entry(&self, weight: &Array, kind: Kind) -> Option<&Conversion> {
        self.entries
            .get(&(weight.graph_identity(), kind))
            .map(Arc::as_ref)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Releases only this installation's claims at a settled execution boundary.
pub(crate) fn trim_budget(
    entries: &InstallationConversions,
    budget: &ConversionRetentionBudget,
) -> Result<
    oi_kit_inference_core::residency::ParameterConversionRetentionTrimReport,
    ConversionRetentionError,
> {
    let mut values: Vec<_> = entries
        .values()
        .map(|entry| {
            entry
                .value
                .lock()
                .unwrap_or_else(|error| error.into_inner())
        })
        .collect();
    if budget
        .report()
        .usage
        .value()
        .expect("exact conversion usage")
        .reserved_payload_bytes
        != 0
    {
        return Err(ConversionRetentionError::Busy);
    }
    let (mut claims, arrays): (Vec<_>, Vec<_>) =
        values.iter_mut().filter_map(|value| value.take()).unzip();
    let result = budget.release_claims(&mut claims);
    drop(values);
    // Native destruction stays outside the conversion entry locks.
    drop(arrays);
    result
}

/// Publication revokes the old source's conversion across aliases in its owner.
pub(crate) fn invalidate(weight: &Array) {
    let Some(owner) = weight.attachment::<ResidentParameterConversions>() else {
        return;
    };
    for kind in [Kind::Float32Promotion, Kind::ProjectionLayout] {
        let Some(entry) = owner.entry(weight, kind) else {
            continue;
        };
        let mut value = entry
            .value
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        entry.parameter.invalidate();
        let retired = value.take();
        drop(value);
        drop(retired);
    }
}

/// Match ordinary F32 promotion; denied admissions use the same matmul fallback.
pub(crate) fn promoted_weight(
    input: &Array,
    weight: &Array,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    if input.dtype() != Dtype::Float32
        || !matches!(weight.dtype(), Dtype::Bfloat16 | Dtype::Float16)
    {
        return Ok(None);
    }
    retained_with(weight, Kind::Float32Promotion, || {
        weight.as_dtype(Dtype::Float32, stream)
    })
}

pub(crate) fn promotion_bytes(array: &Array) -> Result<Option<u64>, ConversionRetentionError> {
    matches!(array.dtype(), Dtype::Bfloat16 | Dtype::Float16)
        .then(|| conversion_retention_payload_bytes(array.size() as u64, 4))
        .transpose()
}

pub(crate) fn retained_with(
    weight: &Array,
    kind: Kind,
    convert: impl FnOnce() -> Result<Array, Exception>,
) -> Result<Option<Array>, Exception> {
    let Some(owner) = weight.attachment::<ResidentParameterConversions>() else {
        return Ok(None);
    };
    let Some(entry) = owner.entry(weight, kind) else {
        return Ok(None);
    };
    let value = entry
        .value
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if let Some((_, array)) = value.as_ref() {
        let array = Arc::clone(array);
        drop(value);
        return Ok(Some(array.as_ref().clone()));
    }
    let Ok(ConversionRetentionAdmission::Reserved(reservation)) =
        entry.parameter.reserve(&owner.budget)
    else {
        return Ok(None);
    };
    drop(value);
    // The reservation restores capacity on errors or invalidation.
    let array = convert()?;
    safemlx::transforms::eval([&array])?;
    let Ok(allocation) = owner.controller.allocation(
        identity("mlx.cached_parameter_conversion"),
        array.nbytes() as u64,
    ) else {
        return Ok(None);
    };
    let mut value = entry
        .value
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let Ok(claim) = reservation.publish(allocation) else {
        return Ok(None);
    };
    let array = Arc::new(array);
    *value = Some((claim, Arc::clone(&array)));
    drop(value);
    Ok(Some(array.as_ref().clone()))
}
