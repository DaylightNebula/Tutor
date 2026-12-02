use ahash::HashMap;

use crate::{data::DataSheet, nodes::{AvailableInput, AvailableOutput, AvailableParam, ModelNode, ModelNodeConstructor, Params, PortSizes}};

/// A kind of node that tools such as the model editor can offer, listed with
/// `inventory::submit! { NodeType::of::<MyNode>("MyNode") }` next to the node's impls.
///
/// Holds the node's [`ModelNodeConstructor`] functions as plain function pointers, so node types
/// can be listed and created without knowing their concrete type.
#[derive(Debug)]
pub struct NodeType {
    pub name: &'static str,
    pub available_params: fn() -> HashMap<&'static str, AvailableParam>,
    pub inputs: fn(&Params) -> anyhow::Result<HashMap<&'static str, AvailableInput>>,
    pub outputs: fn(&Params, &PortSizes) -> anyhow::Result<HashMap<&'static str, AvailableOutput>>,
    pub create: fn(&DataSheet, &Params, &PortSizes) -> anyhow::Result<Box<dyn ModelNode>>
}

impl NodeType {
    /// Lists node type `T` under `name`, which should match its typetag name.
    pub const fn of<T: ModelNodeConstructor + 'static>(name: &'static str) -> Self {
        Self {
            name,
            available_params: T::available_params,
            inputs: T::inputs,
            outputs: T::outputs,
            create: create_boxed::<T>
        }
    }
}

inventory::collect!(NodeType);

/// Every registered node type, sorted by name so menus list them in a stable order.
pub fn node_types() -> Vec<&'static NodeType> {
    let mut types = inventory::iter::<NodeType>
        .into_iter()
        .collect::<Vec<_>>();
    types.sort_by_key(|node_type| node_type.name);
    types
}

/// Creates a node of type `T` behind a `dyn ModelNode`.
fn create_boxed<T: ModelNodeConstructor + 'static>(
    sample_data: &DataSheet,
    params: &Params,
    prev_layer_sizes: &PortSizes
) -> anyhow::Result<Box<dyn ModelNode>> {
    Ok(Box::new(T::new(sample_data, params, prev_layer_sizes)?))
}
