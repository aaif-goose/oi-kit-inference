//! Exercises failure propagation during native materialization through the public loader.
#[path = "support/loadable_text.rs"]
mod loadable_text;

use oi_kit_inference::api::{LoadedModel, LoadedModelLoadError};
use oi_kit_inference_architectures::{
    processor_plan::ArtifactArchitecturePlan as Plan, SelectedPreparation,
};
use oi_kit_inference_backend_candle::{CandleContext, CandlePreparation};
use oi_kit_inference_core::{
    artifact::ArtifactError, backend::DirectLoadFacts, ArtifactInspection, BackendFailureKind,
    ModelLoadAdmission, ModelLoadError, ModelPreparationPlan, ModelSourcePreparation,
    ParallelRankTopology, PreparationAdmission,
};
use oi_kit_inference_runtime::ModelLoadFacts;

type Facts = ModelLoadFacts<CandlePreparation>;

// Remove the backing file after production source preparation has admitted the checkpoint.
// All construction, parameter reads and error conversions run through the ordinary loader.
struct MissingShard(Facts);
struct Prepared(SelectedPreparation);

impl DirectLoadFacts for MissingShard {
    type Request = <Facts as DirectLoadFacts>::Request;
    type Mechanisms = <Facts as DirectLoadFacts>::Mechanisms;

    fn rank(request: &Self::Request) -> Option<ParallelRankTopology> {
        Facts::rank(request)
    }
    fn from_request(request: Self::Request, mechanisms: Self::Mechanisms) -> Self {
        Self(Facts::from_request(request, mechanisms))
    }
}
impl ModelLoadAdmission<Plan> for MissingShard {
    type Error = <Facts as ModelLoadAdmission<Plan>>::Error;
    type SourcePreparation = Prepared;
    fn project_inspection(
        &self,
        inspection: ArtifactInspection<Plan>,
    ) -> Result<ArtifactInspection<Plan>, ArtifactError> {
        self.0.project_inspection(inspection)
    }
    fn select(self, inspection: &ArtifactInspection<Plan>) -> Result<Prepared, Self::Error> {
        self.0.select(inspection).map(Prepared)
    }
}
impl ModelSourcePreparation<Plan> for Prepared {
    type Error = <SelectedPreparation as ModelSourcePreparation<Plan>>::Error;
    type Prepared = <SelectedPreparation as ModelSourcePreparation<Plan>>::Prepared;
    fn admission(&self) -> PreparationAdmission {
        self.0.admission()
    }
    fn prepare(self, plan: ModelPreparationPlan<Plan>) -> Result<Self::Prepared, Self::Error> {
        let shard = plan.inspection().path().join("model.safetensors");
        let prepared = self.0.prepare(plan)?;
        std::fs::remove_file(shard).unwrap();
        Ok(prepared)
    }
}

#[test]
fn materialization_failure_reaches_public_loader() {
    use oi_kit_inference_checkpoint::store::StoreError;
    use std::error::Error;

    let artifact = tempfile::tempdir().unwrap();
    loadable_text::write_loadable_text_artifact(artifact.path());
    LoadedModel::load::<Facts>(CandleContext::cpu(), artifact.path(), Default::default()).unwrap();
    let error = LoadedModel::load::<MissingShard>(
        CandleContext::cpu(),
        artifact.path(),
        Default::default(),
    )
    .err()
    .expect("materialization must read the admitted shard");
    let LoadedModelLoadError::Load(ModelLoadError::Backend(failure)) = error else {
        panic!("expected backend failure, got {error:?}");
    };
    assert_eq!(failure.kind(), BackendFailureKind::Io, "{failure:?}");
    let mut source = failure.source();
    while let Some(error) = source {
        if let Some(StoreError::MissingShard { path, .. }) = error.downcast_ref::<StoreError>() {
            assert_eq!(
                path,
                &artifact
                    .path()
                    .canonicalize()
                    .unwrap()
                    .join("model.safetensors")
            );
            return;
        }
        source = error.source();
    }
    panic!("missing typed checkpoint read failure: {failure:?}");
}
