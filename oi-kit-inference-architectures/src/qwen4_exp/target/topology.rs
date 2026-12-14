//! Invocation memory geometry from the specifications used to build the target.
use super::{MixerSpec, TargetSpec, UnitSpec};
use oi_kit_inference_nn::{residual_streams::GatedResidualSpec, Error};
use oi_kit_inference_runtime::execution_topology::*;

fn residual(
    spec: &GatedResidualSpec,
    projections: &mut Vec<ProjectionTopology>,
) -> Result<u64, Error> {
    for projection in [&spec.down, &spec.up]
        .into_iter()
        .chain(spec.injection.as_ref())
    {
        projections.push(ProjectionTopology::from_spec(projection)?);
    }
    // Normalized streams, sigmoid weights, weighted reduction and injected residual.
    // Include the unfused expansion, product and sum, low-rank SiLU and gate arithmetic.
    Ok(8 * spec.geometry.flattened_width() as u64
        + 3 * spec.down.output as u64
        + 4 * spec.geometry.streams() as u64)
}

fn decoder(
    mixer: &MixerSpec,
    feed_forward: &crate::qwen4_exp::feed_forward::FeedForwardSublayerSpec,
) -> Result<TextLayerTopology, Error> {
    let mut auxiliary = Vec::new();
    let (mixer, ingress) = match mixer {
        MixerSpec::Indexed(s) => {
            let p = &s.parameters.projection;
            auxiliary.push(ProjectionTopology::from_spec(
                &s.parameters.index_projection,
            )?);
            (
                TokenMixerTopology::IndexedAttention {
                    query_heads: p.geometry.query_heads() as u64,
                    kv_heads: p.geometry.key_value_heads() as u64,
                    head_width: p.geometry.key_dimensions() as u64,
                    max_slots: s.selection.token_budget as u64 + s.selection.ratio as u64 - 1,
                    selection_workspace_bytes: s.limits.workspace_bytes,
                    serial_rows: false,
                    projections: p
                        .projections()
                        .into_iter()
                        .map(ProjectionTopology::from_spec)
                        .collect::<Result<_, _>>()?,
                },
                &s.residual,
            )
        }
        MixerSpec::Recurrent(s) => (s.mixer.workspace_topology()?, &s.residual),
    };
    let p = &feed_forward.feed_forward.parameters;
    let shared = FeedForwardTopology::Gated {
        intermediate_size: p.shared.down.input as u64,
        projections: [&p.shared.gate, &p.shared.up, &p.shared.down]
            .into_iter()
            .map(ProjectionTopology::from_spec)
            .collect::<Result<_, _>>()?,
    };
    let routed = FeedForwardTopology::from_grouped_specs(&p.routed.selector, &p.routed.experts)?;
    auxiliary.push(ProjectionTopology::from_spec(&p.shared_gate)?);
    let elements = residual(ingress, &mut auxiliary)?
        + residual(&feed_forward.residual, &mut auxiliary)?
        + ingress.geometry.hidden_size() as u64;
    Ok(TextLayerTopology {
        auxiliary_row_elements: elements,
        auxiliary_projections: auxiliary,
        input_projections: vec![],
        mixer,
        feed_forward: FeedForwardTopology::Additive {
            branches: vec![routed, shared],
        },
        normalization_count: 0,
    })
}

fn lexical(spec: &crate::qwen4_exp::ple::LexicalInjectionSpec) -> Result<TextLayerTopology, Error> {
    let p = &spec.parameters;
    let mixer = TokenMixerTopology::ProjectedConvolution {
        channels: p.convolution.channels as u64,
        kernel: p.convolution.kernel_size as u64,
        dilation: p.convolution.dilation as u64,
        projections: [&p.key, &p.value]
            .map(ProjectionTopology::from_spec)
            .into_iter()
            .collect::<Result<_, _>>()?,
    };
    // Key/query norms, gated broadcast, masked convolution input and residual sum.
    Ok(TextLayerTopology {
        auxiliary_row_elements: 12 * p.geometry.flattened_width() as u64
            + 8 * p.geometry.streams() as u64,
        auxiliary_projections: vec![],
        input_projections: vec![],
        mixer,
        feed_forward: FeedForwardTopology::None,
        normalization_count: 0,
    })
}

impl TargetSpec {
    pub(crate) fn execution_topology(&self) -> Result<TextExecutionTopology, Error> {
        let mut layers = self
            .units
            .iter()
            .map(|unit| match unit {
                UnitSpec::Lexical { spec, .. } => lexical(spec),
                UnitSpec::Decoder {
                    mixer,
                    feed_forward,
                    ..
                } => decoder(mixer, feed_forward),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let last = layers
            .last_mut()
            .ok_or_else(|| Error::backend("empty decoder topology"))?;
        last.auxiliary_row_elements += residual(
            &self.static_parameters.readout,
            &mut last.auxiliary_projections,
        )?;
        Ok(TextExecutionTopology {
            eager_layer_workspace: false,
            bf16_expert_panel: None,
            iterative: None,
            hidden_size: self.config.hidden_size as u64,
            vocabulary_size: self.config.vocabulary as u64,
            layers,
            output: ProjectionTopology::from_spec(&self.static_parameters.output_projection())?,
            output_invocations: 1,
            output_softcap: false,
            selected_parameter_promotion_bytes: None,
            selected_parameter_promotion_payloads: Default::default(),
            projection_storage: Default::default(),
            token_attention: None,
            projection_input_normalizations: Default::default(),
            f32_rms_normalization_gains: Default::default(),
            missing: vec![],
        })
    }
}

impl crate::qwen4_exp::mtp::PredictionSpec {
    pub(crate) fn execution_topology(
        &self,
        output: &ProjectionTopology,
    ) -> Result<TextExecutionTopology, Error> {
        let fusion = &self.shared.fusion;
        let mut layers = Vec::with_capacity(self.units.len());
        for unit in &self.units {
            let mut layer = decoder(&unit.mixer, &unit.feed_forward)?;
            layer
                .auxiliary_projections
                .push(ProjectionTopology::from_spec(&fusion.embedding_projection)?);
            layer
                .auxiliary_projections
                .push(ProjectionTopology::from_spec(&fusion.hidden_projection)?);
            // Hidden projection runs on each stream. Normalized, projected, expanded
            // and combined features have the full flattened residual width.
            layer.auxiliary_row_elements += 5 * fusion.geometry.flattened_width() as u64
                + residual(&self.shared.readout, &mut layer.auxiliary_projections)?;
            layers.push(layer);
        }
        Ok(TextExecutionTopology {
            eager_layer_workspace: false,
            bf16_expert_panel: None,
            iterative: None,
            hidden_size: output.input,
            vocabulary_size: output.output,
            output_invocations: layers.len() as u64,
            layers,
            output: output.clone(),
            output_softcap: false,
            selected_parameter_promotion_bytes: None,
            selected_parameter_promotion_payloads: Default::default(),
            projection_storage: Default::default(),
            token_attention: None,
            projection_input_normalizations: Default::default(),
            f32_rms_normalization_gains: Default::default(),
            missing: vec![],
        })
    }
}
