use std::collections::BTreeSet;

use ahash::{HashMap, HashMapExt};
use anyhow::Context;
use getset::{CopyGetters, Getters};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::{
    data::{DataSheet, DataStorage, DataType, DesignSchema, SchemaEntry},
    graph::{check_format, describe_node, mark_format, model::{GraphModel, GraphNode, ModelPort}, port_sources, static_params},
    nodes::{
        InputSize, PortSizes,
        input_cell::{INPUT_COLUMN, column_of},
        output_cell::OUTPUT_COLUMN,
        registry::node_type
    }
};

/// The `format` field of saved graph designs.
const DESIGNER_FORMAT: &str = "tutor-graph-designer";

/// The newest version of saved graph designs this code reads and the version it writes.  Version
/// 2 lists several sources per input port.
const DESIGNER_VERSION: u32 = 2;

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
/// * rank: When the node was added relative to the others, lower first.
/// * params: Settings changed from their defaults, keyed by param name.
/// * inputs: The output ports feeding each connected input port, keyed by input port name, in
///   the order they are joined side by side.
#[derive(Getters, CopyGetters, Debug, Clone, Serialize, Deserialize)]
pub struct DesignNode {
    #[getset(get = "pub")]
    node_type: String,
    #[getset(get_copy = "pub")]
    rank: u64,
    #[getset(get = "pub")]
    params: HashMap<String, DataStorage>,
    #[getset(get = "pub")]
    #[serde(deserialize_with = "port_sources")]
    inputs: HashMap<String, Vec<DesignPort>>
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
            for sources in node.inputs.values_mut() {
                sources.retain(|source| source.node != id);
            }
            node.inputs.retain(|_, sources| !sources.is_empty());
        }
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

    /// Connects an output port to an input port, after any sources already feeding it.  An input
    /// port with several sources sees them joined side by side in connection order.  The port
    /// names are checked when the graph is built, since a node's ports may depend on its params.
    ///
    /// # Errors
    /// * There is no node `from` or `to`.
    pub fn connect(&mut self, from: Uuid, from_port: &str, to: Uuid, to_port: &str) -> anyhow::Result<()> {
        anyhow::ensure!(self.nodes.contains_key(&from), "no node {from} to connect from");
        self.node_mut(to)?
            .inputs
            .entry(to_port.to_string())
            .or_default()
            .push(DesignPort { node: from, port: from_port.to_string() });
        Ok(())
    }

    /// Disconnects one source of an input port, the first if the same source feeds it twice.
    ///
    /// # Errors
    /// * There is no node `to`, or `from`'s `from_port` does not feed `to_port`.
    pub fn disconnect(&mut self, from: Uuid, from_port: &str, to: Uuid, to_port: &str) -> anyhow::Result<()> {
        let described = self.describe(to);
        let inputs = &mut self.node_mut(to)?.inputs;
        let sources = inputs
            .get_mut(to_port)
            .with_context(|| format!("input port {to_port} of {described} is not connected"))?;
        let index = sources
            .iter()
            .position(|source| source.node == from && source.port == from_port)
            .with_context(|| format!("output port {from_port} of node {from} does not feed input port {to_port} of {described}"))?;
        sources.remove(index);
        if sources.is_empty() { inputs.remove(to_port); }
        Ok(())
    }

    /// Moves the source at index `from` of an input port to index `to`, shifting the sources
    /// between, which changes where its values sit when the sources are joined.
    ///
    /// # Errors
    /// * There is no node `id`, or `port` has no source at `from` or `to`.
    pub fn move_source(&mut self, id: Uuid, port: &str, from: usize, to: usize) -> anyhow::Result<()> {
        let described = self.describe(id);
        let sources = self
            .node_mut(id)?
            .inputs
            .get_mut(port)
            .with_context(|| format!("input port {port} of {described} is not connected"))?;
        anyhow::ensure!(
            from < sources.len() && to < sources.len(),
            "input port {port} of {described} has {} sources, so cannot move source {from} to {to}", sources.len()
        );
        let source = sources.remove(from);
        sources.insert(to, source);
        Ok(())
    }

    /// A readable name for a node, its type and the start of its ID, such as
    /// `Weights node 3f2a9c1e`.  Used in errors in place of the full ID.
    pub fn describe(&self, id: Uuid) -> String {
        match self.nodes.get(&id) {
            Some(node) => describe_node(id, &node.node_type),
            None => format!("missing node {id}")
        }
    }

    /// The data sheet columns this design reads and predicts, worked out from its column nodes:
    /// an input for every `InputColumn` node and an output for every `OutputColumn` node, each
    /// list in the order the nodes were added.  A column read by several nodes is listed once.
    ///
    /// # Errors
    /// * A column node has no column name or an unknown data type.
    /// * A column is given two data types, or is both read and predicted.
    pub fn schema(&self) -> anyhow::Result<DesignSchema> {
        let mut nodes = self.nodes
            .iter()
            .collect::<Vec<_>>();
        nodes.sort_by_key(|(_, node)| node.rank);

        let mut schema = DesignSchema::default();
        let mut seen: HashMap<String, (DataType, bool)> = HashMap::new();
        for (id, node) in nodes {
            let is_input = match node.node_type.as_str() {
                INPUT_COLUMN => true,
                OUTPUT_COLUMN => false,
                _ => continue
            };
            let params = static_params(node_type(&node.node_type)?, &node.params)?;
            let (name, data_type) = column_of(&params).with_context(|| format!("{} is invalid", self.describe(*id)))?;
            anyhow::ensure!(!name.trim().is_empty(), "{} has no column set", self.describe(*id));

            // a column seen before must be read the same way again
            if let Some((found_type, found_input)) = seen.get(name) {
                anyhow::ensure!(*found_input == is_input, "column \"{name}\" is both read and predicted");
                anyhow::ensure!(
                    *found_type == data_type,
                    "column \"{name}\" is given as both {found_type:?} and {data_type:?}"
                );
                continue;
            }
            seen.insert(name.to_string(), (data_type, is_input));
            let entries = if is_input { &mut schema.inputs } else { &mut schema.outputs };
            entries.push(SchemaEntry { name: name.to_string(), data_type });
        }
        Ok(schema)
    }

    /// Builds this graph into a [`GraphModel`] fitted to some sample data.
    ///
    /// Creates the nodes in run order so each is sized from the output ports feeding it, then
    /// runs one sample row end to end so a badly wired graph fails here instead of mid training.
    ///
    /// # Errors
    /// * `sample_data` is empty, or the graph is empty or has a cycle.
    /// * An input port is unconnected, or a connection names a port that does not exist.
    /// * The total width of a port's sources does not match a fixed width input port.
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

    /// Creates one node, sizing each input port as the total width of the already built output
    /// ports feeding it.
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

        // size every input port from the output ports feeding it, in port name order so the
        // first error is always the same one
        let mut ports = available_inputs
            .iter()
            .collect::<Vec<_>>();
        ports.sort_by_key(|(port, _)| **port);
        let mut sizes = PortSizes::with_capacity(ports.len());
        let mut inputs = HashMap::with_capacity(ports.len());
        for (port, available) in ports {
            let sources = design
                .inputs
                .get(*port)
                .filter(|sources| !sources.is_empty())
                .with_context(|| format!("input port {port} is not connected"))?;

            // the port is as wide as all of its sources side by side
            let mut size = 0;
            let mut model_sources = Vec::with_capacity(sources.len());
            for source in sources {
                let source_sizes = built
                    .get(&source.node)
                    .with_context(|| format!("{} was not built before it", self.describe(source.node)))?
                    .node()
                    .output_sizes();
                let (source_port, source_size) = source_sizes
                    .get_key_value(source.port.as_str())
                    .with_context(|| format!("{} has no output port {}", self.describe(source.node), source.port))?;
                size += source_size;
                model_sources.push(ModelPort { node: source.node, port: source_port });
            }
            if let InputSize::Static(expected) = available.size() {
                anyhow::ensure!(
                    *expected == size,
                    "input port {port} takes {expected} values but is fed {size}"
                );
            }

            sizes.insert(*port, size);
            inputs.insert(*port, model_sources);
        }

        let node = (node_type.create)(sample_data, &params, &sizes)?;
        Ok(GraphNode::new(node, node_type.name, params, inputs))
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
                .flatten()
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

    use crate::{data::{DataType, DesignSchema, SchemaEntry}, nodes::{INPUT_PORT, OUTPUT_PORT, input_cell::{COLUMN_PARAM, DATA_TYPE_PARAM}}};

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

    /// Adds an input column node reading `x`.
    pub(crate) fn add_input(designer: &mut GraphDesigner) -> anyhow::Result<Uuid> {
        let id = designer.add_node("InputColumn")?;
        designer.set_param(id, COLUMN_PARAM, DataStorage::Enum("x".into()))?;
        Ok(id)
    }

    /// Adds an output column node predicting `label`.
    pub(crate) fn add_output(designer: &mut GraphDesigner) -> anyhow::Result<Uuid> {
        let id = designer.add_node("OutputColumn")?;
        designer.set_param(id, COLUMN_PARAM, DataStorage::Enum("label".into()))?;
        designer.set_param(id, DATA_TYPE_PARAM, DataStorage::Enum("Enum".into()))?;
        Ok(id)
    }

    /// Input → Weights → ZeroNegative → Weights → Output, giving the designer and the node IDs.
    pub(crate) fn hidden_layer_graph() -> anyhow::Result<(GraphDesigner, [Uuid; 5])> {
        let mut designer = GraphDesigner::new();
        let ids = [
            add_input(&mut designer)?,
            designer.add_node("Weights")?,
            designer.add_node("ZeroNegative")?,
            designer.add_node("Weights")?,
            add_output(&mut designer)?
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

        let accuracy = accuracy(&model.evaluate_encoded(&encoded)?)?;
        assert!(accuracy >= 0.9, "accuracy {accuracy} is too low");
        Ok(())
    }

    #[test]
    fn unconnected_input_ports_fail_to_build() -> anyhow::Result<()> {
        let (mut designer, ids) = hidden_layer_graph()?;
        designer.disconnect(ids[1], OUTPUT_PORT, ids[2], INPUT_PORT)?;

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
        designer.insert_node(input, "InputColumn")?;
        designer.insert_node(weights, "Weights")?;
        designer.insert_node(first_output, "OutputColumn")?;
        designer.insert_node(second_output, "OutputColumn")?;
        designer.set_param(input, COLUMN_PARAM, DataStorage::Enum("x".into()))?;
        for output in [first_output, second_output] {
            designer.set_param(output, COLUMN_PARAM, DataStorage::Enum("label".into()))?;
            designer.set_param(output, DATA_TYPE_PARAM, DataStorage::Enum("Enum".into()))?;
        }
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
    fn errors_name_nodes_by_type_and_short_id() -> anyhow::Result<()> {
        let (mut designer, ids) = hidden_layer_graph()?;
        designer.disconnect(ids[1], OUTPUT_PORT, ids[2], INPUT_PORT)?;

        let error = designer
            .build(&sheet()?)
            .expect_err("graph with an unconnected port built");

        assert!(format!("{error:#}").contains(&designer.describe(ids[2])), "{error:#}");
        Ok(())
    }

    #[test]
    fn nodes_are_named_by_type_and_short_id() -> anyhow::Result<()> {
        let id = Uuid::from_u128(0xabcdef12_0000_0000_0000_000000000000);
        let mut designer = GraphDesigner::new();
        designer.insert_node(id, "Weights")?;

        assert_eq!(designer.describe(id), "Weights node abcdef12");
        Ok(())
    }

    /// Two input branches, each `x` through its own `Weights` node, joined into one `Weights`
    /// node that feeds the output.  Gives the designer and the IDs of the first and second branch
    /// `Weights` nodes and the joining `Weights` node.
    pub(crate) fn joined_branches_graph() -> anyhow::Result<(GraphDesigner, [Uuid; 3])> {
        let mut designer = GraphDesigner::new();
        let first_input = add_input(&mut designer)?;
        let second_input = add_input(&mut designer)?;
        let first = designer.add_node("Weights")?;
        let second = designer.add_node("Weights")?;
        let relu = designer.add_node("ZeroNegative")?;
        let joined = designer.add_node("Weights")?;
        let output = add_output(&mut designer)?;
        designer.set_param(first, "depth", DataStorage::Integer(3))?;
        designer.set_param(second, "depth", DataStorage::Integer(2))?;
        designer.set_param(joined, "depth", DataStorage::Integer(2))?;
        designer.connect(first_input, OUTPUT_PORT, first, INPUT_PORT)?;
        designer.connect(second_input, OUTPUT_PORT, second, INPUT_PORT)?;
        designer.connect(first, OUTPUT_PORT, relu, INPUT_PORT)?;
        designer.connect(relu, OUTPUT_PORT, joined, INPUT_PORT)?;
        designer.connect(second, OUTPUT_PORT, joined, INPUT_PORT)?;
        designer.connect(joined, OUTPUT_PORT, output, INPUT_PORT)?;
        Ok((designer, [first, second, joined]))
    }

    /// The single accuracy score of an evaluation.
    fn accuracy(evaluation: &crate::model::Evaluation) -> anyhow::Result<f32> {
        let [crate::model::ColumnScore::Accuracy { accuracy, .. }] = evaluation.columns().as_slice() else {
            anyhow::bail!("expected one accuracy score but got {evaluation:?}");
        };
        Ok(*accuracy)
    }

    #[test]
    fn joined_branches_train_and_predict() -> anyhow::Result<()> {
        let sheet = sheet()?;
        let (designer, [_, _, joined]) = joined_branches_graph()?;
        let mut model = designer.build(&sheet)?;

        // the joining node sees both branches side by side, 3 + 2 values wide
        assert_eq!(model.nodes()[&joined].inputs()[INPUT_PORT].len(), 2);

        let encoded = model.encode(&sheet)?;
        for _ in 0 .. 500 {
            model.train_encoded(&encoded, 0.05, 4)?;
        }

        let accuracy = accuracy(&model.evaluate_encoded(&encoded)?)?;
        assert!(accuracy >= 0.9, "accuracy {accuracy} is too low");
        for row in sheet.iter() {
            assert_eq!(model.predict(row)?.len(), 1);
        }
        Ok(())
    }

    #[test]
    fn joined_branches_both_get_gradients() -> anyhow::Result<()> {
        let sheet = sheet()?;
        let (designer, [first, second, _]) = joined_branches_graph()?;
        let mut model = designer.build(&sheet)?;
        let saved = |model: &GraphModel, id: Uuid| serde_json::to_value(model.nodes()[&id].node());
        let before = [saved(&model, first)?, saved(&model, second)?];

        model.train(&sheet, 0.05, 20)?;

        // a node that got no gradient would save exactly as before
        for (id, old) in [first, second].into_iter().zip(before) {
            assert_ne!(saved(&model, id)?, old, "{} did not train", model.describe(&id));
        }
        Ok(())
    }

    #[test]
    fn joined_ports_are_as_wide_as_all_their_sources() -> anyhow::Result<()> {
        let (mut designer, ids) = hidden_layer_graph()?;

        // the output takes 2 values, but two 2 wide sources give 4
        designer.connect(ids[3], OUTPUT_PORT, ids[4], INPUT_PORT)?;

        let error = designer
            .build(&sheet()?)
            .expect_err("graph with too wide a port built");

        assert!(format!("{error:#}").contains("needs 2 scores but is fed 4"), "{error:#}");
        Ok(())
    }

    #[test]
    fn disconnect_removes_one_source() -> anyhow::Result<()> {
        let (mut designer, [first, second, joined]) = joined_branches_graph()?;
        let relu = designer.nodes()[&joined].inputs()[INPUT_PORT][0].node;

        designer.disconnect(relu, OUTPUT_PORT, joined, INPUT_PORT)?;

        assert_eq!(designer.nodes()[&joined].inputs()[INPUT_PORT], vec![DesignPort { node: second, port: OUTPUT_PORT.into() }]);
        assert!(designer.disconnect(first, OUTPUT_PORT, joined, INPUT_PORT).is_err());
        designer.build(&sheet()?)?;
        Ok(())
    }

    #[test]
    fn move_source_reorders_the_join() -> anyhow::Result<()> {
        let (mut designer, [_, second, joined]) = joined_branches_graph()?;

        designer.move_source(joined, INPUT_PORT, 1, 0)?;

        assert_eq!(designer.nodes()[&joined].inputs()[INPUT_PORT][0].node, second);
        assert!(designer.move_source(joined, INPUT_PORT, 0, 2).is_err());
        designer.build(&sheet()?)?;
        Ok(())
    }

    #[test]
    fn removing_a_branch_keeps_the_other_source() -> anyhow::Result<()> {
        let (mut designer, [first, second, joined]) = joined_branches_graph()?;
        let relu = designer.nodes()[&joined].inputs()[INPUT_PORT][0].node;

        designer.remove_node(relu)?;
        designer.remove_node(first)?;

        assert_eq!(designer.nodes()[&joined].inputs()[INPUT_PORT].len(), 1);
        assert_eq!(designer.nodes()[&joined].inputs()[INPUT_PORT][0].node, second);
        Ok(())
    }

    #[test]
    fn schemas_come_from_the_column_nodes_in_order() -> anyhow::Result<()> {
        let (designer, _) = joined_branches_graph()?;

        // both branches read x, which is listed once
        assert_eq!(designer.schema()?, DesignSchema {
            inputs: vec![SchemaEntry { name: "x".into(), data_type: DataType::Decimal }],
            outputs: vec![SchemaEntry { name: "label".into(), data_type: DataType::Enum }]
        });
        assert_eq!(designer.schema()?.to_schema().iter().count(), 2);
        Ok(())
    }

    #[test]
    fn conflicting_or_unset_columns_have_no_schema() -> anyhow::Result<()> {
        let (mut designer, _) = hidden_layer_graph()?;
        let other = add_input(&mut designer)?;
        designer.set_param(other, DATA_TYPE_PARAM, DataStorage::Enum("Integer".into()))?;
        let conflict = designer.schema().expect_err("x given two data types");

        designer.set_param(other, COLUMN_PARAM, DataStorage::Enum("label".into()))?;
        designer.set_param(other, DATA_TYPE_PARAM, DataStorage::Enum("Enum".into()))?;
        let both = designer.schema().expect_err("label read and predicted");

        designer.set_param(other, COLUMN_PARAM, DataStorage::Enum(" ".into()))?;
        let unset = designer.schema().expect_err("blank column listed");

        assert!(format!("{conflict:#}").contains("given as both Decimal and Integer"), "{conflict:#}");
        assert!(format!("{both:#}").contains("both read and predicted"), "{both:#}");
        assert!(format!("{unset:#}").contains("has no column set"), "{unset:#}");
        Ok(())
    }
}
