use ahash::HashMap;
use derive_more::{Deref, DerefMut};
use getset::{CopyGetters, Getters};
use uuid::{Uuid, uuid};

use crate::{graph::{Graph, GraphNodeType, GraphNodeTypeId}, nodes::{AvailableInput, AvailableOutput, Parameter, Params, registry::NodeType}};

const ID: Uuid = uuid!("01a24e71-dbf3-7298-940f-af96af72cb1c");

#[derive(Deref, DerefMut, Clone)]
pub struct DesignGraph(Graph<DesignNode, Uuid>);

#[derive(Clone, Getters, CopyGetters)]
pub struct DesignNode {
    #[getset(get_copy = "pub")]
    id: Uuid,
    #[getset(get = "pub")]
    params: HashMap<Uuid, Parameter>,
    #[getset(get_copy = "pub")]
    inputs: fn(&Params) -> anyhow::Result<HashMap<Uuid, AvailableInput>>,
    #[getset(get_copy = "pub")]
    outputs: fn(&Params, &HashMap<Uuid, usize>) -> anyhow::Result<HashMap<Uuid, AvailableOutput>>,
}

impl GraphNodeType for DesignNode {
    fn type_id() -> Uuid { ID }
}

impl GraphNodeTypeId for DesignNode {
    fn get_type_id(&self) -> Uuid { ID }
}

impl DesignNode {
    pub fn from_type_id(node_type_id: Uuid) -> anyhow::Result<Self> {
        let node_type = NodeType::find(node_type_id)?;
        let params = (node_type.available_params)();
        let inputs = node_type.inputs;
        let outputs = node_type.outputs;

        Ok(DesignNode {
            id: node_type.id,
            params,
            inputs,
            outputs
        })
    }
}
