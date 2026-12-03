use ahash::HashMap;

use crate::{data::DataSheet, nodes::{AvailableInput, AvailableOutput, AvailableParam, ModelNode, ModelNodeConstructor, Params, PortSizes}};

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
    pub available_params: fn() -> HashMap<&'static str, AvailableParam>,
    pub inputs: fn(&Params) -> anyhow::Result<HashMap<&'static str, AvailableInput>>,
    pub outputs: fn(&Params, &PortSizes) -> anyhow::Result<HashMap<&'static str, AvailableOutput>>,
    pub create: fn(&DataSheet, &Params, &PortSizes) -> anyhow::Result<Box<dyn ModelNode>>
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
            create: create_boxed::<T>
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
pub fn node_type(name: &str) -> anyhow::Result<&'static NodeType> {
    let mut matches = inventory::iter::<NodeType>
        .into_iter()
        .filter(|node_type| node_type.name == name);
    let Some(found) = matches.next() else { anyhow::bail!("no node type named {name}") };
    anyhow::ensure!(matches.next().is_none(), "more than one node type is registered as {name}");
    Ok(found)
}

/// Creates a node of type `T` behind a `dyn ModelNode`.
fn create_boxed<T: ModelNodeConstructor + 'static>(
    sample_data: &DataSheet,
    params: &Params,
    prev_layer_sizes: &PortSizes
) -> anyhow::Result<Box<dyn ModelNode>> {
    Ok(Box::new(T::new(sample_data, params, prev_layer_sizes)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    use ahash::HashSet;

    use crate::{data::{DataStorage, DataType, DesignSchema, SchemaEntry}, nodes::{InputSize, input_cell::{COLUMN_PARAM, DATA_TYPE_PARAM}}};

    #[test]
    fn node_type_names_are_unique() {
        let mut seen = HashSet::default();
        for node_type in node_types() {
            assert!(seen.insert(node_type.name), "{} is registered more than once", node_type.name);
        }
    }

    #[test]
    fn node_type_names_match_typetag_names() -> anyhow::Result<()> {
        // an enum output with two options, so a 2 wide input suits every node type
        let schema = DesignSchema {
            inputs: vec![SchemaEntry { name: "x".into(), data_type: DataType::Decimal }],
            outputs: vec![SchemaEntry { name: "label".into(), data_type: DataType::Enum }]
        };
        let sheet = DataSheet::from_csv(schema.to_schema(), "x,label\n1,a\n2,b\n")?;

        for node_type in node_types() {
            let mut params = (node_type.available_params)()
                .into_iter()
                .map(|(name, param)| (name, param.default_data().clone()))
                .collect::<Params>();

            // column nodes need a column of the right role, the input x or the output label
            if params.contains_key(COLUMN_PARAM) {
                let (column, data_type) = if (node_type.inputs)(&params)?.is_empty() { ("x", "Decimal") } else { ("label", "Enum") };
                params.insert(COLUMN_PARAM, DataStorage::Enum(column.into()));
                params.insert(DATA_TYPE_PARAM, DataStorage::Enum(data_type.into()));
            }
            let sizes = (node_type.inputs)(&params)?
                .into_iter()
                .map(|(port, input)| match input.size() {
                    InputSize::Inherited => (port, 2),
                    InputSize::Static(size) => (port, *size)
                })
                .collect::<PortSizes>();
            let node = (node_type.create)(&sheet, &params, &sizes)?;

            let saved = serde_json::to_value(&node)?;
            assert_eq!(saved["type"], node_type.name, "typetag name of {} differs", node_type.name);
        }
        Ok(())
    }
}
