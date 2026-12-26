//! Pixtral tower, projector and image replacement for causal and diffusion decoders.
use super::*;
use oi_kit_inference_nn::DeclareLogicalParameters;

pub(super) fn describe(
    g: &mut Builder,
    vision: &crate::pixtral::PixtralConfig,
    projector: &crate::pixtral::vision::specs::ProjectorSpec,
) {
    let declaration = vision.tower();
    let width = declaration.embedding.shape[0] as usize;
    g.node(
        "vision",
        ArchitectureNodeKind::Encoder,
        None,
        None,
        Some(width),
    );
    g.node(
        "vision.processor",
        ArchitectureNodeKind::Processor,
        Some("vision"),
        None,
        None,
    );
    g.get_mut("vision.processor").label =
        "RGB conversion, bounded cubic resize, published normalization and channel-major patches"
            .into();
    g.node(
        "vision.embedding",
        ArchitectureNodeKind::Embedding,
        Some("vision"),
        Some("model.vision_tower.patch_conv"),
        Some(width),
    );
    g.edge(
        "vision.processor",
        "vision.embedding",
        ArchitectureEdgeKind::Data,
    );
    g.node(
        "vision.pre_norm",
        ArchitectureNodeKind::Normalization,
        Some("vision"),
        Some("model.vision_tower.ln_pre"),
        Some(width),
    );
    g.edge(
        "vision.embedding",
        "vision.pre_norm",
        ArchitectureEdgeKind::Data,
    );
    let mut previous = "vision.pre_norm".to_owned();
    let mut executions = Vec::new();
    for (layer, spec) in declaration.layers.iter().enumerate() {
        let block = format!("vision.layers.{layer}");
        let root = &spec.root;
        g.node(
            &block,
            ArchitectureNodeKind::Encoder,
            Some("vision"),
            Some(root),
            Some(width),
        );
        g.get_mut(&block).layer_index = Some(layer);
        g.edge(&previous, &block, ArchitectureEdgeKind::Data);
        let (attention, residual) = g.sublayer(
            &block,
            &block,
            "attention",
            &format!("{root}.attention_norm"),
            &format!("{root}.attention"),
            width,
            ArchitectureNodeKind::Attention,
        );
        g.get_mut(&attention).attention = Some(AttentionAttributes {
            head_sharing: Some(HeadSharing::MultiHead),
            query_heads: Some(spec.attention.geometry.query_heads() as usize),
            key_value_heads: Some(spec.attention.geometry.key_value_heads() as usize),
            key_head_dimension: Some(spec.attention.geometry.key_dimensions() as usize),
            value_head_dimension: Some(spec.attention.geometry.value_dimensions() as usize),
            receptive_field: Some(ReceptiveField::Local { window: None }),
            mechanism: Some(AttentionMechanism::Softmax),
            recurrent: Some(false),
            causal: Some(false),
            positional_encoding: Some(PositionalEncoding::Rotary),
            ..Default::default()
        });
        g.get_mut(&attention).label = "Bidirectional attention within each image; independent two-dimensional rotary positions".into();
        let (ffn, output) = g.sublayer(
            &block,
            &residual,
            "feed_forward",
            &format!("{root}.ffn_norm"),
            &format!("{root}.feed_forward"),
            width,
            ArchitectureNodeKind::FeedForward,
        );
        g.get_mut(&ffn).label = "SwiGLU image feed-forward".into();
        previous = output;
        executions.push(ArchitectureLayerExecution {
            node_id: block,
            physical_layer_index: layer,
        });
    }
    g.descriptor.layer_groups.push(ArchitectureLayerGroup {
        id: "vision".into(),
        label: "Pixtral".into(),
        physical_layer_count: declaration.layers.len(),
        passes: vec![ArchitectureExecutionPass {
            index: 0,
            executions,
        }],
        weight_sharing: LayerWeightSharing::None,
    });
    let parameter_root = |p: &oi_kit_inference_nn::ParameterSpec| {
        p.id.as_str()
            .strip_suffix(".weight")
            .expect("declared projector weight")
            .to_owned()
    };
    let text_width = projector.second.output as usize;
    g.node(
        "vision.projector",
        ArchitectureNodeKind::Projector,
        None,
        None,
        Some(text_width),
    );
    if let Some(spatial) = &projector.spatial {
        let norms = spatial
            .norm
            .logical_parameters()
            .expect("declared projector norm");
        for (node, kind, parameter, label) in [
            (
                "vision.projector.norm",
                ArchitectureNodeKind::Normalization,
                parameter_root(norms[0].parameter),
                "Pre-merger RMS normalization",
            ),
            (
                "vision.projector.merge",
                ArchitectureNodeKind::Projector,
                parameter_root(&spatial.merger.weight),
                "Channel-major spatial unfold and learned merger",
            ),
        ] {
            g.node(node, kind, Some("vision.projector"), Some(&parameter), None);
            g.get_mut(node).label = label.into();
            g.edge(&previous, node, ArchitectureEdgeKind::Data);
            previous = node.into();
        }
    }
    for (node, kind, parameter, label) in [
        (
            "vision.projector.linear_1",
            ArchitectureNodeKind::Projector,
            parameter_root(&projector.first.weight),
            "Image-to-text projection followed by GELU",
        ),
        (
            "vision.projector.linear_2",
            ArchitectureNodeKind::Projector,
            parameter_root(&projector.second.weight),
            "Final image-to-text projection",
        ),
    ] {
        g.node(node, kind, Some("vision.projector"), Some(&parameter), None);
        g.get_mut(node).label = label.into();
        g.edge(&previous, node, ArchitectureEdgeKind::Data);
        previous = node.into();
    }
    g.edge(&previous, "vision.projector", ArchitectureEdgeKind::Data);
    g.node(
        "assembly",
        ArchitectureNodeKind::ModalityMerge,
        None,
        None,
        Some(text_width),
    );
    g.get_mut("assembly").label = "Projected image features replace image-pad positions; row and end markers remain token embeddings".into();
    for edge in &mut g.descriptor.edges {
        if edge.from == "embedding" {
            edge.from = "assembly".into();
        }
    }
    g.edge("embedding", "assembly", ArchitectureEdgeKind::Data);
    g.edge("vision.projector", "assembly", ArchitectureEdgeKind::Data);
    if let Some(spatial) = &projector.spatial {
        media_hook(
            g,
            "vision.projector.norm",
            "model.multi_modal_projector.norm.output".into(),
            spatial.norm.dimensions as usize,
            false,
        );
        media_hook(
            g,
            "vision.projector.merge",
            "model.multi_modal_projector.patch_merger.output".into(),
            spatial.merger.output as usize,
            true,
        );
    }
    for (node, path, hidden, projected) in [
        (
            "vision.projector.linear_1",
            "model.multi_modal_projector.linear_1.output",
            projector.first.output as usize,
            true,
        ),
        (
            "vision.projector.linear_1",
            "model.multi_modal_projector.gelu.output",
            projector.first.output as usize,
            true,
        ),
        (
            "vision.projector.linear_2",
            "model.multi_modal_projector.linear_2.output",
            projector.second.output as usize,
            true,
        ),
    ] {
        media_hook(g, node, path.into(), hidden, projected);
    }
    for index in 0..vision.num_hidden_layers as usize {
        let node = format!("vision.layers.{index}");
        let path = format!("model.vision_tower.transformer.layers.{index}");
        for (suffix, boundary) in [
            ("attention.norm", "attention_norm.output"),
            ("attention", "attention.output"),
            ("attention.residual", "attention.residual"),
            ("feed_forward.norm", "ffn_norm.output"),
            ("feed_forward", "feed_forward.output"),
            ("feed_forward.residual", "feed_forward.residual"),
        ] {
            media_hook(
                g,
                &format!("{node}.{suffix}"),
                format!("{path}.{boundary}"),
                width,
                false,
            );
        }
    }
}

fn media_hook(g: &mut Builder, node: &str, path: String, width: usize, projected: bool) {
    let mut shape = axes(width);
    shape[1].name = "media".into();
    shape[1].dimension = if projected {
        SymbolicDimension::ProjectedMediaPositions
    } else {
        SymbolicDimension::MediaPositions
    };
    let first = g.descriptor.observations.points.len();
    g.component_observation(node, path, "Packed image activation", shape);
    for point in &mut g.descriptor.observations.points[first..] {
        point.decode = false;
        point.requirements.push(ObservationRequirement::MediaInput);
    }
}
