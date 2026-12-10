use ahash::HashMap;
use derive_more::Deref;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{graph::Graph, nodes::ModelNodeBuilder};

#[derive(Deref, Clone, Serialize, Deserialize)]
pub struct DesignGraph(Graph<Box<dyn ModelNodeBuilder>, Uuid>);

impl DesignGraph {
    /// An empty design with no nodes.
    pub fn new() -> Self {
        Self(Graph { nodes: HashMap::default(), type_lookup: HashMap::default() })
    }
}

impl Default for DesignGraph {
    fn default() -> Self { Self::new() }
}

impl DesignGraph {
    pub fn add<B: ModelNodeBuilder + 'static>(&mut self, builder: B) -> anyhow::Result<Uuid> {
        let inputs = builder.inputs();
        let id = self.0.insert(Box::new(builder));
        for (input_id, (output_node, output_id)) in inputs {
            self.0.link(output_node, output_id, id, input_id)?;
        }
        return Ok(id);
    }
}
