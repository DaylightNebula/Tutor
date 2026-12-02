use std::collections::BTreeSet;

use ahash::{HashMap, HashMapExt};
use anyhow::Context;
use getset::Getters;
use uuid::Uuid;

use crate::{
    data::{DataSheet, DataStorage},
    graph::model::{GraphModel, GraphNode, ModelPort},
    nodes::{InputSize, Params, PortSizes, registry::{NodeType, node_types}}
};

/// The graph of a model before it is fitted to any data, built into a [`GraphModel`] once sample
/// data is available.
///
/// Nodes are named by their registered [`NodeType`] and wired output port to input port.  Nothing
/// but node types and param names is checked until the graph is built, so nodes may be added and
/// connected in any order.
///
/// Fields:
/// * nodes: Every node of the graph, keyed by its ID.
#[derive(Getters, Default, Debug, Clone)]
pub struct GraphDesigner {
    #[getset(get = "pub")]
    nodes: HashMap<Uuid, DesignNode>
}

/// One node of a [`GraphDesigner`].
///
/// Fields:
/// * node_type: The name of the node's registered [`NodeType`].
/// * params: Settings changed from their defaults, keyed by param name.
/// * inputs: The output port feeding each connected input port, keyed by input port name.
#[derive(Getters, Debug, Clone)]
pub struct DesignNode {
    #[getset(get = "pub")]
    node_type: String,
    #[getset(get = "pub")]
    params: HashMap<String, DataStorage>,
    #[getset(get = "pub")]
    inputs: HashMap<String, DesignPort>
}

/// An output port of a node in a [`GraphDesigner`].
///
/// Fields:
/// * node: The ID of the node.
/// * port: The name of the output port.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DesignPort {
    pub node: Uuid,
    pub port: String
}

impl GraphDesigner {
    /// Creates an empty graph.
    pub fn new() -> Self { Self::default() }

    /// Adds a node of a registered type with default params and nothing connected, and gives its
    /// new ID.
    ///
    /// # Errors
    /// * No node type is registered as `node_type`.
    pub fn add_node(&mut self, node_type: &str) -> anyhow::Result<Uuid> {
        find_node_type(node_type)?;

        let id = Uuid::new_v4();
        self.nodes.insert(id, DesignNode {
            node_type: node_type.to_string(),
            params: HashMap::new(),
            inputs: HashMap::new()
        });
        Ok(id)
    }

    /// Removes a node and every connection reading from it.
    ///
    /// # Errors
    /// * There is no node `id`.
    pub fn remove_node(&mut self, id: Uuid) -> anyhow::Result<()> {
        self.nodes
            .remove(&id)
            .with_context(|| format!("no node {id} to remove"))?;
        for node in self.nodes.values_mut() {
            node.inputs.retain(|_, source| source.node != id);
        }
        Ok(())
    }

    /// Changes one of a node's params.
    ///
    /// # Errors
    /// * There is no node `id`, or its type has no param `name`.
    pub fn set_param(&mut self, id: Uuid, name: &str, value: DataStorage) -> anyhow::Result<()> {
        let node = self.node_mut(id)?;
        let available = (find_node_type(&node.node_type)?.available_params)();
        anyhow::ensure!(available.contains_key(name), "{} nodes have no param {name}", node.node_type);

        node.params.insert(name.to_string(), value);
        Ok(())
    }

    /// Connects an output port to an input port, replacing whatever fed that input port before.
    /// The port names are checked when the graph is built, since a node's ports may depend on its
    /// params.
    ///
    /// # Errors
    /// * There is no node `from` or `to`.
    pub fn connect(&mut self, from: Uuid, from_port: &str, to: Uuid, to_port: &str) -> anyhow::Result<()> {
        anyhow::ensure!(self.nodes.contains_key(&from), "no node {from} to connect from");
        self.node_mut(to)?
            .inputs
            .insert(to_port.to_string(), DesignPort { node: from, port: from_port.to_string() });
        Ok(())
    }

    /// Disconnects whatever feeds an input port, if anything.
    ///
    /// # Errors
    /// * There is no node `to`.
    pub fn disconnect(&mut self, to: Uuid, to_port: &str) -> anyhow::Result<()> {
        self.node_mut(to)?
            .inputs
            .remove(to_port);
        Ok(())
    }

    /// Builds this graph into a [`GraphModel`] fitted to some sample data.
    ///
    /// Creates the nodes in run order so each is sized from the output ports feeding it, then
    /// runs one sample row end to end so a badly wired graph fails here instead of mid training.
    ///
    /// # Errors
    /// * `sample_data` is empty, or the graph is empty or has a cycle.
    /// * An input port is unconnected, or a connection names a port that does not exist.
    /// * A connection's width does not match a fixed width input port.
    /// * A node cannot be created from its params and the sample data.
    /// * The graph has no input or output nodes, or cannot run the sample row.
    pub fn build(&self, sample_data: &DataSheet) -> anyhow::Result<GraphModel> {
        let first_row = sample_data
            .iter()
            .next()
            .context("sample data is empty")?;

        let order = run_order(&self.nodes)?;
        let mut nodes = HashMap::with_capacity(order.len());
        for id in &order {
            let node = build_node(*id, self.node(*id)?, &nodes, sample_data)?;
            nodes.insert(*id, node);
        }

        let model = GraphModel::new(nodes, order)?;
        model
            .predict(first_row)
            .context("graph does not fit the sample data")?;
        Ok(model)
    }

    /// The node with the given ID.
    fn node(&self, id: Uuid) -> anyhow::Result<&DesignNode> {
        self.nodes
            .get(&id)
            .with_context(|| format!("no node {id}"))
    }

    /// The node with the given ID, mutably.
    fn node_mut(&mut self, id: Uuid) -> anyhow::Result<&mut DesignNode> {
        self.nodes
            .get_mut(&id)
            .with_context(|| format!("no node {id}"))
    }
}

/// Creates one node, sizing its input ports from the already built nodes feeding them.
fn build_node(
    id: Uuid,
    design: &DesignNode,
    built: &HashMap<Uuid, GraphNode>,
    sample_data: &DataSheet
) -> anyhow::Result<GraphNode> {
    let node_type = find_node_type(&design.node_type)?;
    let params = static_params(node_type, design)?;
    let available_inputs = (node_type.inputs)(&params)
        .with_context(|| format!("failed to list the input ports of node {id}"))?;

    // a connection to a port the node does not have is a mistake, not something to ignore
    if let Some(port) = design.inputs.keys().find(|port| !available_inputs.contains_key(port.as_str())) {
        anyhow::bail!("node {id} has no input port {port}");
    }

    // size every input port from the output port feeding it
    let mut sizes = PortSizes::with_capacity(available_inputs.len());
    let mut inputs = HashMap::with_capacity(available_inputs.len());
    for (port, available) in &available_inputs {
        let source = design
            .inputs
            .get(*port)
            .with_context(|| format!("input port {port} of node {id} is not connected"))?;
        let source_sizes = built
            .get(&source.node)
            .with_context(|| format!("node {} was not built before node {id}", source.node))?
            .node()
            .output_sizes();
        let (source_port, size) = source_sizes
            .get_key_value(source.port.as_str())
            .with_context(|| format!("node {} has no output port {}", source.node, source.port))?;
        if let InputSize::Static(expected) = available.size() {
            anyhow::ensure!(
                expected == size,
                "input port {port} of node {id} takes {expected} values but is fed {size}"
            );
        }

        sizes.insert(*port, *size);
        inputs.insert(*port, ModelPort { node: source.node, port: source_port });
    }

    let node = (node_type.create)(sample_data, &params, &sizes)
        .with_context(|| format!("failed to create {} node {id}", design.node_type))?;
    Ok(GraphNode::new(node, inputs))
}

/// The registered node type named `name`.
fn find_node_type(name: &str) -> anyhow::Result<&'static NodeType> {
    node_types()
        .into_iter()
        .find(|node_type| node_type.name == name)
        .with_context(|| format!("no node type named {name}"))
}

/// Every param of a node, its set value or else the default, keyed by the node type's own names.
fn static_params(node_type: &NodeType, design: &DesignNode) -> anyhow::Result<Params> {
    let available = (node_type.available_params)();
    if let Some(name) = design.params.keys().find(|name| !available.contains_key(name.as_str())) {
        anyhow::bail!("{} nodes have no param {name}", node_type.name);
    }

    Ok(available
        .into_iter()
        .map(|(name, param)| {
            let value = design.params
                .get(name)
                .unwrap_or(param.default_data())
                .clone();
            (name, value)
        })
        .collect())
}

/// Orders the nodes so every node comes after all of its inputs.  Nodes are taken in ID order
/// whenever several are ready, so the same graph always runs in the same order.
fn run_order(nodes: &HashMap<Uuid, DesignNode>) -> anyhow::Result<Vec<Uuid>> {
    anyhow::ensure!(!nodes.is_empty(), "graph has no nodes");

    // count the distinct nodes each node waits on and list the nodes each one feeds
    let mut waiting = HashMap::with_capacity(nodes.len());
    let mut feeds: HashMap<Uuid, Vec<Uuid>> = HashMap::with_capacity(nodes.len());
    for (id, node) in nodes {
        let sources = node.inputs
            .values()
            .map(|source| source.node)
            .collect::<BTreeSet<_>>();
        waiting.insert(*id, sources.len());
        for source in sources {
            anyhow::ensure!(nodes.contains_key(&source), "node {id} reads from missing node {source}");
            feeds
                .entry(source)
                .or_default()
                .push(*id);
        }
    }

    // repeatedly take the lowest ready node and release the nodes it feeds
    let mut ready = waiting
        .iter()
        .filter(|(_, count)| **count == 0)
        .map(|(id, _)| *id)
        .collect::<BTreeSet<_>>();
    let mut order = Vec::with_capacity(nodes.len());
    while let Some(id) = ready.pop_first() {
        order.push(id);
        for next in feeds.get(&id).into_iter().flatten() {
            let count = waiting
                .get_mut(next)
                .with_context(|| format!("node {next} is missing"))?;
            *count -= 1;
            if *count == 0 { ready.insert(*next); }
        }
    }

    anyhow::ensure!(
        order.len() == nodes.len(),
        "{} nodes depend on a cycle and could never run", nodes.len() - order.len()
    );
    Ok(order)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::{data::{DataType, DesignSchema, SchemaEntry}, nodes::{INPUT_PORT, OUTPUT_PORT}};

    /// A sheet with input `x` (decimal) and output `label` (enum), `high` above 10.
    fn sheet() -> anyhow::Result<DataSheet> {
        let schema = DesignSchema {
            inputs: vec![SchemaEntry { name: "x".into(), data_type: DataType::Decimal }],
            outputs: vec![SchemaEntry { name: "label".into(), data_type: DataType::Enum }]
        };
        let mut csv = String::from("x,label\n");
        for i in 0 .. 20 {
            csv.push_str(&format!("{i},{}\n", if i > 10 { "high" } else { "low" }));
        }
        DataSheet::from_csv(schema.to_schema(), &csv)
    }

    /// Input → Weights → ZeroNegative → Weights → Output, giving the designer and the node IDs.
    fn hidden_layer_graph() -> anyhow::Result<(GraphDesigner, [Uuid; 5])> {
        let mut designer = GraphDesigner::new();
        let ids = [
            designer.add_node("InputSchema")?,
            designer.add_node("Weights")?,
            designer.add_node("ZeroNegative")?,
            designer.add_node("Weights")?,
            designer.add_node("OutputSchema")?
        ];
        designer.set_param(ids[1], "depth", DataStorage::Integer(4))?;
        designer.set_param(ids[3], "depth", DataStorage::Integer(2))?;
        for pair in ids.windows(2) {
            designer.connect(pair[0], OUTPUT_PORT, pair[1], INPUT_PORT)?;
        }
        Ok((designer, ids))
    }

    #[test]
    fn built_graphs_learn_the_sample_data() -> anyhow::Result<()> {
        let sheet = sheet()?;
        let (designer, _) = hidden_layer_graph()?;
        let mut model = designer.build(&sheet)?;

        let encoded = model.encode(&sheet)?;
        for _ in 0 .. 500 {
            model.train_encoded(&encoded, 0.05, 4)?;
        }

        let scores = model.evaluate_encoded(&encoded)?;
        let [crate::model::ColumnScore::Accuracy { accuracy, .. }] = scores.as_slice() else {
            anyhow::bail!("expected one accuracy score but got {scores:?}");
        };
        assert!(*accuracy >= 0.9, "accuracy {accuracy} is too low");
        Ok(())
    }

    #[test]
    fn unconnected_input_ports_fail_to_build() -> anyhow::Result<()> {
        let (mut designer, ids) = hidden_layer_graph()?;
        designer.disconnect(ids[2], INPUT_PORT)?;

        let error = designer
            .build(&sheet()?)
            .expect_err("graph with an unconnected port built");

        assert!(format!("{error:#}").contains("is not connected"), "{error:#}");
        Ok(())
    }

    #[test]
    fn cycles_fail_to_build() -> anyhow::Result<()> {
        let (mut designer, ids) = hidden_layer_graph()?;
        designer.connect(ids[3], OUTPUT_PORT, ids[1], INPUT_PORT)?;

        let error = designer
            .build(&sheet()?)
            .expect_err("graph with a cycle built");

        assert!(format!("{error:#}").contains("cycle"), "{error:#}");
        Ok(())
    }

    #[test]
    fn mismatched_widths_fail_to_build() -> anyhow::Result<()> {
        let (mut designer, ids) = hidden_layer_graph()?;
        designer.set_param(ids[3], "depth", DataStorage::Integer(3))?;

        assert!(designer.build(&sheet()?).is_err());
        Ok(())
    }

    #[test]
    fn unknown_node_types_and_params_are_rejected() -> anyhow::Result<()> {
        let mut designer = GraphDesigner::new();
        assert!(designer.add_node("NotANode").is_err());

        let id = designer.add_node("Weights")?;
        assert!(designer.set_param(id, "not_a_param", DataStorage::Integer(1)).is_err());
        Ok(())
    }

    #[test]
    fn removing_a_node_drops_connections_reading_from_it() -> anyhow::Result<()> {
        let (mut designer, ids) = hidden_layer_graph()?;
        designer.remove_node(ids[2])?;

        assert!(designer.nodes()[&ids[3]].inputs().is_empty());
        Ok(())
    }
}
