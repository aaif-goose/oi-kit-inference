//! Exact shared text, draft-only low-rank, and independently owned Pixtral semantics.
use super::*;
use crate::{decoder::Config, nemotron_labs_diffusion::FamilyConfig};

pub(super) fn describe(g: &mut Builder, config: &FamilyConfig) {
    families::dense(g, config, None, config.text_declaration().as_ref());
    for layer in 0..config.num_hidden_layers() as usize {
        if config.is_causal() {
            break;
        }
        let node = format!("decoder.layers.{layer}.attention");
        g.get_mut(&node).label =
            "Shared causal or prefix-and-block attention; request-local visibility".into();
        if let Some(attention) = &mut g.get_mut(&node).attention {
            attention.causal = None;
        }
        if let Some(adapter) = config.draft_parameters() {
            let declaration = adapter.layer(layer).expect("retained draft adapter layer");
            let root = &declaration.root;
            let projection = declaration.projection();
            let down = format!("{root}.down");
            let up = format!("{root}.up");
            let sum = format!("{root}.sum");
            let parent = format!("decoder.layers.{layer}");
            g.node(
                &down,
                ArchitectureNodeKind::Projector,
                Some(&parent),
                Some(
                    projection
                        .down
                        .weight
                        .id
                        .as_str()
                        .strip_suffix(".weight")
                        .expect("declared adapter matrix"),
                ),
                Some(projection.down.output as usize),
            );
            g.get_mut(&down).label = "Draft-only low-rank reduction of attention channels".into();
            g.node(
                &up,
                ArchitectureNodeKind::Projector,
                Some(&parent),
                Some(
                    projection
                        .up
                        .weight
                        .id
                        .as_str()
                        .strip_suffix(".weight")
                        .expect("declared adapter matrix"),
                ),
                Some(projection.up.output as usize),
            );
            g.get_mut(&up).label = format!(
                "Draft-only expansion, alpha/rank scale {}",
                projection.scale
            );
            g.node(
                &sum,
                ArchitectureNodeKind::Sum,
                Some(&parent),
                None,
                Some(projection.up.output as usize),
            );
            g.get_mut(&sum).label = "Shared attention output plus draft-only low-rank write".into();
            g.edge(&node, &down, ArchitectureEdgeKind::Data);
            g.edge(&down, &up, ArchitectureEdgeKind::Data);
            g.edge(&node, &sum, ArchitectureEdgeKind::Data);
            g.edge(&up, &sum, ArchitectureEdgeKind::Data);
            let residual = format!("decoder.layers.{layer}.attention.residual");
            for edge in &mut g.descriptor.edges {
                if edge.from == node && edge.to == residual {
                    edge.from = sum.clone();
                }
            }
        }
    }
    let Some(vision) = &config.vision else {
        return;
    };
    super::pixtral::describe(
        g,
        vision,
        config.projector().expect("validated Pixtral projector"),
    );
}
