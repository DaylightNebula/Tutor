use ahash::HashMap;
use anyhow::Context;
use derive_more::{Deref, DerefMut};
use getset::{CopyGetters, Getters};
use serde::{Deserialize, Serialize};
use uuid::{Uuid, uuid};

use crate::{data::DataStorage, graph::{Graph, GraphNodeType, GraphNodeTypeId}, nodes::{AvailableInput, AvailableOutput, Parameter, registry::NodeType}};

const ID: Uuid = uuid!("01a24e71-dbf3-7298-940f-af96af72cb1c");

#[derive(Deref, DerefMut, Clone, Serialize, Deserialize)]
pub struct DesignGraph(Graph<DesignNode, Uuid>);

impl DesignGraph {
    /// An empty design with no nodes.
    pub fn new() -> Self {
        Self(Graph { nodes: HashMap::default(), type_lookup: HashMap::default() })
    }
}

impl Default for DesignGraph {
    fn default() -> Self { Self::new() }
}

/// One node of a design: its node type and the values of its params.  Saved as just its node
/// type's ID and param values, its node type's functions are looked up again when loaded.
///
/// Fields:
/// * id: The ID of the node's type in the node type registry.
/// * params: The value of every param the node type takes with these values, keyed by param ID.
/// * inputs: The node type's `ModelNodeConstructor::inputs`.
/// * outputs: The node type's `ModelNodeConstructor::outputs`.
#[derive(Clone, Getters, CopyGetters, Serialize, Deserialize)]
#[serde(into = "SavedDesignNode", try_from = "SavedDesignNode")]
pub struct DesignNode {
    #[getset(get_copy = "pub")]
    id: Uuid,
    #[getset(get = "pub")]
    params: HashMap<Uuid, DataStorage>,
    #[getset(get_copy = "pub")]
    inputs: fn(&HashMap<Uuid, DataStorage>) -> anyhow::Result<HashMap<Uuid, AvailableInput>>,
    #[getset(get_copy = "pub")]
    outputs: fn(&HashMap<Uuid, DataStorage>, &HashMap<Uuid, usize>) -> anyhow::Result<HashMap<Uuid, AvailableOutput>>,
}

impl GraphNodeType for DesignNode {
    fn type_id() -> Uuid { ID }
}

impl GraphNodeTypeId for DesignNode {
    fn get_type_id(&self) -> Uuid { ID }
}

impl DesignNode {
    /// A node of the registered node type `node_type_id` with every param at its default.
    pub fn from_type_id(node_type_id: Uuid) -> anyhow::Result<Self> {
        let node_type = NodeType::find(node_type_id)?;
        let params = (node_type.available_params)(&HashMap::default())
            .into_iter()
            .map(|(param, parameter)| (param, parameter.default_data().clone()))
            .collect();

        Ok(DesignNode {
            id: node_type.id,
            params,
            inputs: node_type.inputs,
            outputs: node_type.outputs
        })
    }

    /// Every param the node type takes with this node's values, keyed by param ID.
    pub fn available_params(&self) -> anyhow::Result<HashMap<Uuid, Parameter>> {
        Ok((NodeType::find(self.id)?.available_params)(&self.params))
    }

    /// Sets the value of param `param`.  Params the node type only takes because of other values,
    /// such as one per output, are added at their default or dropped as needed.
    ///
    /// # Errors
    /// * The node type takes no param `param`, or `value` is not one of its choices.
    pub fn set_param(&mut self, param: Uuid, value: DataStorage) -> anyhow::Result<()> {
        self.set_params([(param, value)].into_iter().collect())
    }

    /// Sets the value of every param in `values` at once, see `set_param`.
    ///
    /// # Errors
    /// * The node type takes no param in `values`, or a value is not one of its param's choices.
    pub fn set_params(&mut self, values: HashMap<Uuid, DataStorage>) -> anyhow::Result<()> {
        let node_type = NodeType::find(self.id)?;
        let mut merged = self.params.clone();
        merged.extend(values.clone());

        // check every value against the params the node type takes with them set
        let available = (node_type.available_params)(&merged);
        for (param, value) in &values {
            let parameter = available
                .get(param)
                .with_context(|| format!("{} nodes have no param {param}", node_type.display_name))?;
            if let (Some(choices), DataStorage::Enum(choice)) = (parameter.choices(), value) {
                anyhow::ensure!(
                    choices.contains(choice),
                    "\"{choice}\" is not a choice of {}, use one of {}", parameter.display_name(), choices.join(", ")
                );
            }
        }

        // keep every param the node type now takes, starting new ones at their default
        self.params = available
            .into_iter()
            .map(|(param, parameter)| {
                let value = merged
                    .get(&param)
                    .cloned()
                    .unwrap_or_else(|| parameter.default_data().clone());
                (param, value)
            })
            .collect();
        Ok(())
    }
}


/// The saved form of a [`DesignNode`].
///
/// Fields:
/// * node_type: The ID of the node's type in the node type registry.
/// * params: The value of every param, keyed by param ID.
#[derive(Serialize, Deserialize)]
struct SavedDesignNode {
    node_type: Uuid,
    params: HashMap<Uuid, DataStorage>
}

impl From<DesignNode> for SavedDesignNode {
    fn from(node: DesignNode) -> Self {
        Self { node_type: node.id, params: node.params }
    }
}

impl TryFrom<SavedDesignNode> for DesignNode {
    type Error = anyhow::Error;

    fn try_from(saved: SavedDesignNode) -> anyhow::Result<Self> {
        let mut node = Self::from_type_id(saved.node_type)?;
        node.set_params(saved.params)?;
        Ok(node)
    }
}
