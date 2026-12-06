use ahash::HashMap;

use crate::{data::DataSheet, nodes::{AvailableInput, AvailableOutput, Parameter, ModelNode, ModelNodeConstructor, Params}};

/// A kind of node that tools such as the model editor can offer, listed with
/// `inventory::submit! { NodeType::of::<MyNode>("MyNode", "My Node") }` next to the node's impls.
///
/// Holds the node's [`ModelNodeConstructor`] functions as plain function pointers, so node types
/// can be listed and created without knowing their concrete type.
///
/// Fields:
/// * name: The stable ID designs are saved with.  Must be unique and match the node's typetag
///   name, and should never change once designs use it.
/// * display_name: The name shown to users, free to change.
/// * available_params: The node type's `ModelNodeConstructor::available_params`.
/// * inputs: The node type's `ModelNodeConstructor::inputs`.
/// * outputs: The node type's `ModelNodeConstructor::outputs`.
/// * create: The node type's `ModelNodeConstructor::new`, boxed as a `dyn ModelNode`.
#[derive(Debug)]
pub struct NodeType {
    pub name: &'static str,
    pub display_name: &'static str,
    pub available_params: fn() -> HashMap<&'static str, Parameter>,
    pub inputs: fn(&Params) -> anyhow::Result<HashMap<&'static str, AvailableInput>>,
    pub outputs: fn(&Params, &HashMap<&'static str, usize>) -> anyhow::Result<HashMap<&'static str, AvailableOutput>>,
    pub create: fn(&DataSheet, &Params, &HashMap<&'static str, usize>) -> anyhow::Result<Box<dyn ModelNode>>
}

impl NodeType {
    /// Lists node type `T` under the stable ID `name`, which must match its typetag name, shown
    /// to users as `display_name`.
    pub const fn of<T: ModelNodeConstructor + 'static>(name: &'static str, display_name: &'static str) -> Self {
        Self {
            name,
            display_name,
            available_params: T::available_params,
            inputs: T::inputs,
            outputs: T::outputs,
            create: |sample_data, params, prev_layer_sizes| Ok(Box::new(T::new(sample_data, params, prev_layer_sizes)?))
        }
    }
}

inventory::collect!(NodeType);

/// Every registered node type, sorted by display name so menus list them in a stable order.
pub fn node_types() -> Vec<&'static NodeType> {
    let mut types = inventory::iter::<NodeType>
        .into_iter()
        .collect::<Vec<_>>();
    types.sort_by_key(|node_type| (node_type.display_name, node_type.name));
    types
}

/// The node type registered under the stable ID `name`.
///
/// # Errors
/// * No node type, or more than one, is registered as `name`.
pub fn find_node_type(name: &str) -> anyhow::Result<&'static NodeType> {
    let mut matches = inventory::iter::<NodeType>
        .into_iter()
        .filter(|node_type| node_type.name == name);
    let Some(found) = matches.next() else { anyhow::bail!("no node type named {name}") };
    anyhow::ensure!(matches.next().is_none(), "more than one node type is registered as {name}");
    Ok(found)
}
