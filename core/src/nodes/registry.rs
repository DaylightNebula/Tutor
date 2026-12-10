use ahash::HashMap;
use uuid::Uuid;

use crate::{data::{DataSheet, DataStorage}, nodes::{AvailableInput, AvailableOutput, ModelNode, ModelNodeConstructor, Parameter}};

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
    pub id: Uuid,
    pub display_name: &'static str,
    pub available_params: fn(&HashMap<Uuid, DataStorage>) -> HashMap<Uuid, Parameter>,
    pub inputs: fn(&HashMap<Uuid, DataStorage>) -> anyhow::Result<HashMap<Uuid, AvailableInput>>,
    pub outputs: fn(&HashMap<Uuid, DataStorage>, &HashMap<Uuid, usize>) -> anyhow::Result<HashMap<Uuid, AvailableOutput>>,
    pub create: fn(&DataSheet, &HashMap<Uuid, DataStorage>, &HashMap<Uuid, usize>) -> anyhow::Result<Box<dyn ModelNode>>
}

impl NodeType {
    /// Lists node type `T` under the stable ID `name`, which must match its typetag name, shown
    /// to users as `display_name`.
    pub const fn of<T: ModelNodeConstructor + 'static>(id: Uuid, display_name: &'static str) -> Self {
        Self {
            id,
            display_name,
            available_params: T::available_params,
            inputs: T::inputs,
            outputs: T::outputs,
            create: |sample_data, params, prev_layer_sizes| Ok(Box::new(T::new(sample_data, params, prev_layer_sizes)?))
        }
    }

    /// Every registered node type, sorted by display name so menus list them in a stable order.
    pub fn all() -> Vec<&'static NodeType> {
        let mut types = inventory::iter::<NodeType>
            .into_iter()
            .collect::<Vec<_>>();
        types.sort_by_key(|node_type| (node_type.display_name, node_type.id));
        types
    }

    /// The node type registered under the stable ID `name`.
    ///
    /// # Errors
    /// * No node type, or more than one, is registered as `name`.
    pub fn find(id: Uuid) -> anyhow::Result<&'static NodeType> {
        let mut matches = inventory::iter::<NodeType>
            .into_iter()
            .filter(|node_type| node_type.id == id);
        let Some(found) = matches.next() else { anyhow::bail!("no node type named {id}") };
        anyhow::ensure!(matches.next().is_none(), "more than one node type is registered as {id}");
        Ok(found)
    }
}

inventory::collect!(NodeType);
