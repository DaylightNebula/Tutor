use std::collections::BTreeSet;

use ahash::{HashMap, HashMapExt};
use anyhow::Context;
use getset::{CopyGetters, Getters};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::{
    data::{DataSheet, DataStorage},
    graph::{check_format, describe_node, mark_format, model::{GraphModel, GraphNode, ModelPort}, static_params},
    nodes::{InputSize, PortSizes, registry::node_type}
};

/// The `format` field of saved graph designs.
const DESIGNER_FORMAT: &str = "tutor-graph-designer";

/// The newest version of saved graph designs this code reads and the version it writes.
const DESIGNER_VERSION: u32 = 1;

/// The graph of a model before it is fitted to any data, built into a [`GraphModel`] once sample
/// data is available.
///
/// Nodes are named by their registered [`NodeType`](crate::nodes::registry::NodeType) and wired output port to input port.  Nothing
/// but node types and param names is checked until the graph is built, so nodes may be added and
/// connected in any order.  Wherever the order of nodes matters, such as the run order or the
/// order of a model's predictions, ties go to the node added first, so the same graph always
/// builds the same way whatever its random IDs.
///
/// Fields:
/// * nodes: Every node of the graph, keyed by its ID.
/// * next_rank: The rank the next added node gets.
#[derive(Getters, Default, Debug, Clone, Serialize, Deserialize)]
pub struct GraphDesigner {
    #[getset(get = "pub")]
    nodes: HashMap<Uuid, DesignNode>,
    next_rank: u64
}

/// One node of a [`GraphDesigner`].
///
/// Fields:
/// * node_type: The stable ID of the node's registered [`NodeType`](crate::nodes::registry::NodeType).
/// * label: An optional name for the node, used in place of its ID in errors.
/// * rank: When the node was added relative to the others, lower first.
/// * params: Settings changed from their defaults, keyed by param name.
/// * inputs: The output port feeding each connected input port, keyed by input port name.
#[derive(Getters, CopyGetters, Debug, Clone, Serialize, Deserialize)]
pub struct DesignNode {
    #[getset(get = "pub")]
    node_type: String,
    #[getset(get = "pub")]
    label: Option<String>,
    #[getset(get_copy = "pub")]
    rank: u64,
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DesignPort {
    pub node: Uuid,
    pub port: String
}

impl GraphDesigner {
    /// Creates an empty graph.
    pub fn new() -> Self { Self::default() }

    /// Reads a graph design from json written by `serialize`.
    ///
    /// # Errors
    /// * `json` is not json, not a graph design, or from a newer version, see `check_format`.
    /// * A node's type is no longer registered.
    pub fn deserialize(json: &str) -> anyhow::Result<Self> {
        let saved = serde_json::from_str::<Value>(json).context("the file is not valid json")?;
        check_format(&saved, DESIGNER_FORMAT, DESIGNER_VERSION)?;
        let mut designer = serde_json::from_value::<Self>(saved).context("the file is not a valid graph design")?;

        // every node type must still be registered, checked earliest added first so the first
        // error is always the same one
        let mut ids = designer.nodes
            .iter()
            .map(|(id, node)| (node.rank, *id))
            .collect::<Vec<_>>();
        ids.sort();
        for (_, id) in ids {
            node_type(&designer.node(id)?.node_type).with_context(|| format!("cannot load {}", designer.describe(id)))?;
        }

        // nodes added from now on must rank after every loaded node, even in hand edited files
        let after_loaded = designer.nodes
            .values()
            .map(|node| node.rank + 1)
            .max()
            .unwrap_or(0);
        designer.next_rank = designer.next_rank.max(after_loaded);
        Ok(designer)
    }

    /// Writes this graph design as json, marked with its format and version, to be read back by
    /// `deserialize`.
    ///
    /// # Errors
    /// * The design cannot be written as json.
    pub fn serialize(&self) -> anyhow::Result<String> {
        let mut saved = serde_json::to_value(self)?;
        mark_format(&mut saved, DESIGNER_FORMAT, DESIGNER_VERSION)?;
        Ok(serde_json::to_string(&saved)?)
    }

    /// Adds a node of a registered type with a fresh random ID, default params, and nothing
    /// connected, and gives its ID.
    ///
    /// # Errors
    /// * No node type is registered as `node_type`.
    pub fn add_node(&mut self, node_type: &str) -> anyhow::Result<Uuid> {
        let id = Uuid::new_v4();
        self.insert_node(id, node_type)?;
        Ok(id)
    }

    /// Adds a node with a given ID, for callers such as an editor that track their own IDs or
    /// re-add a removed node.  The node is ranked after every node already in the graph.
    ///
    /// # Errors
    /// * A node with `id` already exists.
    /// * No node type is registered as `node_type`.
    pub fn insert_node(&mut self, id: Uuid, node_type_name: &str) -> anyhow::Result<()> {
        anyhow::ensure!(!self.nodes.contains_key(&id), "a node with ID {id} already exists");
        node_type(node_type_name)?;

        self.nodes.insert(id, DesignNode {
            node_type: node_type_name.to_string(),
            label: None,
            rank: self.next_rank,
            params: HashMap::new(),
            inputs: HashMap::new()
        });
        self.next_rank += 1;
        Ok(())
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

    /// Names a node, or clears its name with `None`.  Labels need not be unique.
    ///
    /// # Errors
    /// * There is no node `id`.
    pub fn set_label(&mut self, id: Uuid, label: Option<String>) -> anyhow::Result<()> {
        self.node_mut(id)?.label = label;
        Ok(())
    }

    /// Changes one of a node's params.
    ///
    /// # Errors
    /// * There is no node `id`, or its type has no param `name`.
    pub fn set_param(&mut self, id: Uuid, name: &str, value: DataStorage) -> anyhow::Result<()> {
        let described = self.describe(id);
        let node = self.node_mut(id)?;
        let available = (node_type(&node.node_type)?.available_params)();
        anyhow::ensure!(available.contains_key(name), "{described} has no param {name}");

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

    /// A readable name for a node, such as `Weights node "hidden"`, or `Weights node 3f2a9c1e`
    /// when it has no label.  Used in errors in place of the full ID.
    pub fn describe(&self, id: Uuid) -> String {
        match self.nodes.get(&id) {
            Some(node) => describe_node(id, &node.node_type, node.label.as_deref()),
            None => format!("missing node {id}")
        }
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

        let order = self.run_order()?;
        let mut nodes = HashMap::with_capacity(order.len());
        for id in &order {
            let node = self
                .build_node(*id, &nodes, sample_data)
                .with_context(|| format!("failed to build {}", self.describe(*id)))?;
            nodes.insert(*id, node);
        }

        let model = GraphModel::new(nodes, order)?;
        model
            .predict(first_row)
            .context("graph does not fit the sample data")?;
        Ok(model)
    }

    /// Creates one node, sizing its input ports from the already built nodes feeding them.
    fn build_node(
        &self,
        id: Uuid,
        built: &HashMap<Uuid, GraphNode>,
        sample_data: &DataSheet
    ) -> anyhow::Result<GraphNode> {
        let design = self.node(id)?;
        let node_type = node_type(&design.node_type)?;
        let params = static_params(node_type, &design.params)?;
        let available_inputs = (node_type.inputs)(&params).context("failed to list its input ports")?;

        // a connection to a port the node does not have is a mistake, not something to ignore
        let mut connected = design.inputs
            .keys()
            .collect::<Vec<_>>();
        connected.sort();
        if let Some(port) = connected.into_iter().find(|port| !available_inputs.contains_key(port.as_str())) {
            anyhow::bail!("it has no input port {port}");
        }

        // size every input port from the output port feeding it, in port name order so the
        // first error is always the same one
        let mut ports = available_inputs
            .iter()
            .collect::<Vec<_>>();
        ports.sort_by_key(|(port, _)| **port);
        let mut sizes = PortSizes::with_capacity(ports.len());
        let mut inputs = HashMap::with_capacity(ports.len());
        for (port, available) in ports {
            let source = design
                .inputs
                .get(*port)
                .with_context(|| format!("input port {port} is not connected"))?;
            let source_sizes = built
                .get(&source.node)
                .with_context(|| format!("{} was not built before it", self.describe(source.node)))?
                .node()
                .output_sizes();
            let (source_port, size) = source_sizes
                .get_key_value(source.port.as_str())
                .with_context(|| format!("{} has no output port {}", self.describe(source.node), source.port))?;
            if let InputSize::Static(expected) = available.size() {
                anyhow::ensure!(
                    expected == size,
                    "input port {port} takes {expected} values but is fed {size}"
                );
            }

            sizes.insert(*port, *size);
            inputs.insert(*port, ModelPort { node: source.node, port: source_port });
        }

        let node = (node_type.create)(sample_data, &params, &sizes)?;
        Ok(GraphNode::new(node, node_type.name, design.label.clone(), params, inputs))
    }

    /// Orders the nodes so every node comes after all of its inputs.  Whenever several nodes are
    /// ready the one added first is taken, so the same graph always runs in the same order.
    fn run_order(&self) -> anyhow::Result<Vec<Uuid>> {
        anyhow::ensure!(!self.nodes.is_empty(), "graph has no nodes");

        // count the distinct nodes each node waits on and list the nodes each one feeds
        let mut waiting = HashMap::with_capacity(self.nodes.len());
        let mut feeds: HashMap<Uuid, Vec<Uuid>> = HashMap::with_capacity(self.nodes.len());
        for (id, node) in &self.nodes {
            let sources = node.inputs
                .values()
                .map(|source| source.node)
                .collect::<BTreeSet<_>>();
            waiting.insert(*id, sources.len());
            for source in sources {
                anyhow::ensure!(
                    self.nodes.contains_key(&source),
                    "{} reads from missing node {source}", self.describe(*id)
                );
                feeds
                    .entry(source)
                    .or_default()
                    .push(*id);
            }
        }

        // repeatedly take the earliest added ready node and release the nodes it feeds
        let mut ready = BTreeSet::new();
        for (id, count) in &waiting {
            if *count == 0 { ready.insert((self.node(*id)?.rank, *id)); }
        }
        let mut order = Vec::with_capacity(self.nodes.len());
        while let Some((_, id)) = ready.pop_first() {
            order.push(id);
            for next in feeds.get(&id).into_iter().flatten() {
                let count = waiting
                    .get_mut(next)
                    .with_context(|| format!("node {next} is missing"))?;
                *count -= 1;
                if *count == 0 { ready.insert((self.node(*next)?.rank, *next)); }
            }
        }

        // name the nodes that never ran, earliest added first
        if order.len() < self.nodes.len() {
            let ran = order
                .iter()
                .collect::<BTreeSet<_>>();
            let mut stuck = self.nodes
                .iter()
                .filter(|(id, _)| !ran.contains(id))
                .map(|(id, node)| (node.rank, *id))
                .collect::<Vec<_>>();
            stuck.sort();
            let names = stuck
                .into_iter()
                .map(|(_, id)| self.describe(id))
                .collect::<Vec<_>>()
                .join(", ");
            anyhow::bail!("these nodes depend on a cycle and could never run: {names}");
        }
        Ok(order)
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    use crate::{data::{DataType, DesignSchema, SchemaEntry}, nodes::{INPUT_PORT, OUTPUT_PORT}};

    /// A sheet with input `x` (decimal) and output `label` (enum), `high` above 10.
    pub(crate) fn sheet() -> anyhow::Result<DataSheet> {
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
    pub(crate) fn hidden_layer_graph() -> anyhow::Result<(GraphDesigner, [Uuid; 5])> {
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

    #[test]
    fn ties_go_to_the_node_added_first_not_the_lowest_id() -> anyhow::Result<()> {
        // two output nodes reading the same scores, the later one with the lower ID
        let [input, weights, first_output, second_output] = [8, 9, 7, 1].map(Uuid::from_u128);
        let mut designer = GraphDesigner::new();
        designer.insert_node(input, "InputSchema")?;
        designer.insert_node(weights, "Weights")?;
        designer.insert_node(first_output, "OutputSchema")?;
        designer.insert_node(second_output, "OutputSchema")?;
        designer.set_param(weights, "depth", DataStorage::Integer(2))?;
        designer.connect(input, OUTPUT_PORT, weights, INPUT_PORT)?;
        designer.connect(weights, OUTPUT_PORT, first_output, INPUT_PORT)?;
        designer.connect(weights, OUTPUT_PORT, second_output, INPUT_PORT)?;

        let model = designer.build(&sheet()?)?;

        assert_eq!(model.order(), &[input, weights, first_output, second_output]);
        assert_eq!(model.output_nodes(), &[first_output, second_output]);
        Ok(())
    }

    #[test]
    fn inserted_nodes_keep_their_id_and_reject_duplicates() -> anyhow::Result<()> {
        let id = Uuid::from_u128(42);
        let mut designer = GraphDesigner::new();
        designer.insert_node(id, "Weights")?;

        assert!(designer.nodes().contains_key(&id));
        assert!(designer.insert_node(id, "Weights").is_err());
        Ok(())
    }

    #[test]
    fn errors_name_nodes_by_label() -> anyhow::Result<()> {
        let (mut designer, ids) = hidden_layer_graph()?;
        designer.set_label(ids[2], Some("relu".into()))?;
        designer.disconnect(ids[2], INPUT_PORT)?;

        let error = designer
            .build(&sheet()?)
            .expect_err("graph with an unconnected port built");

        assert!(format!("{error:#}").contains("ZeroNegative node \"relu\""), "{error:#}");
        Ok(())
    }

    #[test]
    fn unlabelled_nodes_are_named_by_type_and_short_id() -> anyhow::Result<()> {
        let id = Uuid::from_u128(0xabcdef12_0000_0000_0000_000000000000);
        let mut designer = GraphDesigner::new();
        designer.insert_node(id, "Weights")?;

        assert_eq!(designer.describe(id), "Weights node abcdef12");
        Ok(())
    }
}
