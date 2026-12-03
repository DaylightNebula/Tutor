use std::collections::BTreeMap;

use ahash::{HashMap, HashMapExt};
use anyhow::Context;
use getset::Getters;
use ndarray::{Array2, ArrayView2, Axis};
use rand::seq::SliceRandom;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::{
    data::{DataSheet, DataStorage},
    graph::{check_format, describe_node, mark_format, static_params},
    model::ColumnScore,
    nodes::{ModelNode, Params, inputs::InputNode, outputs::OutputNode, registry::node_type}
};

/// The `format` field of saved graph models.
const MODEL_FORMAT: &str = "tutor-graph-model";

/// The newest version of saved graph models this code reads and the version it writes.
const MODEL_VERSION: u32 = 1;

/// A trainable graph of [`ModelNode`]s, built by a
/// [`GraphDesigner`](crate::graph::designer::GraphDesigner).
///
/// Input nodes encode data sheet rows, every other node runs once the output ports feeding it are
/// filled, and output nodes score and decode their outputs.
///
/// Fields:
/// * nodes: Every node of the graph, keyed by its ID.
/// * order: The node IDs in an order where every node comes after the nodes feeding it, ties
///   going to the node added to the designer first.
/// * input_nodes: The IDs of the nodes that read data sheet rows, in run order.
/// * output_nodes: The IDs of the nodes that predict data sheet columns, in run order, so their
///   predictions and scores always come in the same order.
#[derive(Getters, Debug)]
pub struct GraphModel {
    #[getset(get = "pub")]
    nodes: HashMap<Uuid, GraphNode>,
    #[getset(get = "pub")]
    order: Vec<Uuid>,
    #[getset(get = "pub")]
    input_nodes: Vec<Uuid>,
    #[getset(get = "pub")]
    output_nodes: Vec<Uuid>
}

/// A created node of a [`GraphModel`] and the output ports feeding it.
///
/// Fields:
/// * node: The node.
/// * node_type: The stable ID of the node's registered type.
/// * label: The node's optional name from the designer, used in errors.
/// * params: Every setting the node was created with, kept so its ports can be listed again.
/// * inputs: The output port feeding each of the node's input ports, keyed by input port.
#[derive(Getters, Debug)]
pub struct GraphNode {
    #[getset(get = "pub")]
    node: Box<dyn ModelNode>,
    #[getset(get = "pub")]
    node_type: &'static str,
    #[getset(get = "pub")]
    label: Option<String>,
    #[getset(get = "pub")]
    params: Params,
    #[getset(get = "pub")]
    inputs: HashMap<&'static str, ModelPort>
}

/// An output port of a node in a [`GraphModel`].
///
/// Fields:
/// * node: The ID of the node.
/// * port: The name of the output port.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelPort {
    pub node: Uuid,
    pub port: &'static str
}

/// The rows of a data sheet encoded for a [`GraphModel`], reused across epochs.
///
/// Fields:
/// * rows: Number of data sheet rows encoded.
/// * inputs: Every input node's encoded output ports, keyed by node ID.
/// * targets: Every output node's encoded expected values, keyed by node ID.
#[derive(Getters, Clone, Debug)]
pub struct EncodedGraphSheet {
    #[getset(get = "pub")]
    rows: usize,
    #[getset(get = "pub")]
    inputs: NodeOutputs,
    #[getset(get = "pub")]
    targets: HashMap<Uuid, Array2<f32>>
}

/// The saved form of a [`GraphModel`].  Maps are sorted so the same model always saves the same
/// text.
///
/// Fields:
/// * order: The run order.
/// * nodes: Every node, keyed by ID.
#[derive(Serialize, Deserialize)]
struct SavedModel {
    order: Vec<Uuid>,
    nodes: BTreeMap<Uuid, SavedNode>
}

/// The saved form of a [`GraphNode`], with owned port and param names.
///
/// Fields:
/// * node_type: The stable ID of the node's registered type.
/// * label: The node's optional name.
/// * params: Every setting the node was created with.
/// * inputs: The output port feeding each input port, keyed by input port.
/// * node: The node itself, saved by typetag under its type's name.
#[derive(Serialize, Deserialize)]
struct SavedNode {
    node_type: String,
    label: Option<String>,
    params: BTreeMap<String, DataStorage>,
    inputs: BTreeMap<String, SavedPort>,
    node: Value
}

/// The saved form of a [`ModelPort`].
///
/// Fields:
/// * node: The ID of the node.
/// * port: The name of the output port.
#[derive(Serialize, Deserialize)]
struct SavedPort {
    node: Uuid,
    port: String
}

/// One node's arrays, keyed by port.
type PortArrays = HashMap<&'static str, Array2<f32>>;

/// Every node's output ports for one batch, keyed by node ID.
type NodeOutputs = HashMap<Uuid, PortArrays>;

impl GraphNode {
    /// Pairs a created node with its type, label, and the output ports feeding it.
    pub(crate) fn new(
        node: Box<dyn ModelNode>,
        node_type: &'static str,
        label: Option<String>,
        params: Params,
        inputs: HashMap<&'static str, ModelPort>
    ) -> Self {
        Self { node, node_type, label, params, inputs }
    }

    /// This node in its saved form.
    fn save(&self) -> anyhow::Result<SavedNode> {
        Ok(SavedNode {
            node_type: self.node_type.to_string(),
            label: self.label.clone(),
            params: self.params
                .iter()
                .map(|(name, value)| (name.to_string(), value.clone()))
                .collect(),
            inputs: self.inputs
                .iter()
                .map(|(port, source)| (port.to_string(), SavedPort { node: source.node, port: source.port.to_string() }))
                .collect(),
            node: serde_json::to_value(&self.node)?
        })
    }

    /// Restores a saved node, looking its port and param names back up through its node type and
    /// the already restored nodes feeding it.
    fn restore(saved: SavedNode, restored: &HashMap<Uuid, GraphNode>) -> anyhow::Result<Self> {
        let node_type = node_type(&saved.node_type)?;
        let found_type = saved.node
            .get("type")
            .and_then(Value::as_str)
            .context("the saved node has no type")?;
        anyhow::ensure!(
            found_type == node_type.name,
            "the node is saved as a {found_type} but listed as a {}", node_type.name
        );
        let params = static_params(node_type, &saved.params.into_iter().collect())?;

        // the saved connections must be exactly the node type's input ports
        let available_inputs = (node_type.inputs)(&params).context("failed to list its input ports")?;
        if let Some(port) = saved.inputs.keys().find(|port| !available_inputs.contains_key(port.as_str())) {
            anyhow::bail!("it has no input port {port}");
        }
        let mut ports = available_inputs
            .into_keys()
            .collect::<Vec<_>>();
        ports.sort();

        // point every input port at the restored output port feeding it
        let mut inputs = HashMap::with_capacity(ports.len());
        for port in ports {
            let source = saved.inputs
                .get(port)
                .with_context(|| format!("input port {port} is not connected"))?;
            let source_node = restored
                .get(&source.node)
                .with_context(|| format!("node {} is missing or does not run before it", source.node))?;
            let source_port = *source_node.node
                .output_sizes()
                .get_key_value(source.port.as_str())
                .with_context(|| format!("{} has no output port {}", source_node.describe(source.node), source.port))?
                .0;
            inputs.insert(port, ModelPort { node: source.node, port: source_port });
        }

        let node = serde_json::from_value::<Box<dyn ModelNode>>(saved.node).context("failed to read the node")?;
        Ok(Self::new(node, node_type.name, saved.label, params, inputs))
    }

    /// A readable name for this node, whose ID is `id`, such as `Weights node "hidden"`.
    pub fn describe(&self, id: Uuid) -> String {
        describe_node(id, self.node_type, self.label.as_deref())
    }
}

impl EncodedGraphSheet {
    /// Picks out the given rows of every input and target, in the given order.
    fn select(&self, rows: &[usize]) -> Self {
        let inputs = self.inputs
            .iter()
            .map(|(id, ports)| {
                let ports = ports
                    .iter()
                    .map(|(port, array)| (*port, array.select(Axis(0), rows)))
                    .collect();
                (*id, ports)
            })
            .collect();
        let targets = self.targets
            .iter()
            .map(|(id, array)| (*id, array.select(Axis(0), rows)))
            .collect();

        Self { rows: rows.len(), inputs, targets }
    }
}

impl GraphModel {
    /// Wraps created nodes in their run order and finds the input and output nodes.
    pub(crate) fn new(nodes: HashMap<Uuid, GraphNode>, order: Vec<Uuid>) -> anyhow::Result<Self> {
        let find = |is_kind: fn(&dyn ModelNode) -> bool| {
            order
                .iter()
                .filter(|id| nodes
                    .get(*id)
                    .is_some_and(|node| is_kind(node.node.as_ref())))
                .copied()
                .collect::<Vec<_>>()
        };
        let input_nodes = find(|node| node.as_input_node().is_some());
        let output_nodes = find(|node| node.as_output_node().is_some());
        anyhow::ensure!(!input_nodes.is_empty(), "graph has no input nodes");
        anyhow::ensure!(!output_nodes.is_empty(), "graph has no output nodes");

        Ok(Self { nodes, order, input_nodes, output_nodes })
    }

    /// Reads a graph model from json written by `serialize`, ready to predict or keep training.
    ///
    /// # Errors
    /// * `json` is not json, not a graph model, or from a newer version, see `check_format`.
    /// * A node's type is no longer registered, or does not match how the node was saved.
    /// * A connection names a missing node or port, or the run order puts a node before the
    ///   nodes feeding it.
    /// * The graph has no input or output nodes.
    pub fn deserialize(json: &str) -> anyhow::Result<Self> {
        let saved = serde_json::from_str::<Value>(json).context("the file is not valid json")?;
        check_format(&saved, MODEL_FORMAT, MODEL_VERSION)?;
        let SavedModel { order, nodes: mut saved_nodes } = serde_json::from_value(saved).context("the file is not a valid graph model")?;

        // restore in run order so every node's sources are restored before it
        let mut nodes = HashMap::with_capacity(saved_nodes.len());
        for id in &order {
            let saved_node = saved_nodes
                .remove(id)
                .with_context(|| format!("node {id} is in the run order twice or was not saved"))?;
            let name = describe_node(*id, &saved_node.node_type, saved_node.label.as_deref());
            let node = GraphNode::restore(saved_node, &nodes).with_context(|| format!("cannot load {name}"))?;
            nodes.insert(*id, node);
        }
        if let Some(id) = saved_nodes.keys().next() {
            anyhow::bail!("node {id} is saved but not in the run order");
        }

        Self::new(nodes, order)
    }

    /// Writes this model as json, marked with its format and version, to be read back by
    /// `deserialize`.  Gradients part way through a batch are not saved.
    ///
    /// # Errors
    /// * A node cannot be written as json.
    pub fn serialize(&self) -> anyhow::Result<String> {
        let nodes = self.nodes
            .iter()
            .map(|(id, node)| Ok((*id, node.save().with_context(|| format!("cannot save {}", node.describe(*id)))?)))
            .collect::<anyhow::Result<BTreeMap<_, _>>>()?;
        let mut saved = serde_json::to_value(SavedModel { order: self.order.clone(), nodes })?;
        mark_format(&mut saved, MODEL_FORMAT, MODEL_VERSION)?;
        Ok(serde_json::to_string(&saved)?)
    }

    /// Encodes the inputs and expected outputs of every row of a data sheet.
    ///
    /// # Errors
    /// * `data` has no rows or a row cannot be encoded.
    pub fn encode(&self, data: &DataSheet) -> anyhow::Result<EncodedGraphSheet> {
        let rows = data
            .iter()
            .collect::<Vec<_>>();
        anyhow::ensure!(!rows.is_empty(), "no rows to encode");

        // expected values for every output node
        let mut targets = HashMap::with_capacity(self.output_nodes.len());
        for id in &self.output_nodes {
            let encoded = self
                .output_node(id)?
                .encode_targets(&rows)
                .with_context(|| format!("failed to encode targets for {}", self.describe(id)))?;
            targets.insert(*id, encoded);
        }

        Ok(EncodedGraphSheet { rows: rows.len(), inputs: self.encode_inputs(&rows)?, targets })
    }

    /// Predicts every output column of a data sheet row, each paired with its column index.
    ///
    /// # Errors
    /// * The row cannot be encoded, a node fails to run, or an output cannot be decoded.
    pub fn predict(&self, row: &[DataStorage]) -> anyhow::Result<Vec<(usize, DataStorage)>> {
        let outputs = self.forward(&self.encode_inputs(&[row])?)?;

        let mut predictions = Vec::new();
        for id in &self.output_nodes {
            let decoded = self
                .output_node(id)?
                .decode_outputs(&views(node_outputs(&outputs, id)?))?
                .into_iter()
                .next()
                .with_context(|| format!("{} gave no prediction for the row", self.describe(id)))?;
            predictions.extend(decoded);
        }
        Ok(predictions)
    }

    /// Trains one epoch over every row of a data sheet, giving the average loss.
    ///
    /// # Errors
    /// * The rows cannot be encoded or training fails, see `train_encoded`.
    pub fn train(&mut self, data: &DataSheet, learning_rate: f32, batch_size: usize) -> anyhow::Result<f32> {
        let encoded = self.encode(data)?;
        self.train_encoded(&encoded, learning_rate, batch_size)
    }

    /// Trains one epoch over shuffled batches of encoded rows, stepping every node once per
    /// batch, and gives the average loss.
    ///
    /// # Errors
    /// * `data` has no rows or `batch_size` is 0.
    /// * A node fails to run forwards or backwards, or to step.
    pub fn train_encoded(
        &mut self,
        data: &EncodedGraphSheet,
        learning_rate: f32,
        batch_size: usize
    ) -> anyhow::Result<f32> {
        anyhow::ensure!(data.rows > 0, "no rows to train on");
        anyhow::ensure!(batch_size > 0, "batch size must be at least 1");

        let mut order = (0 .. data.rows).collect::<Vec<_>>();
        order.shuffle(&mut rand::thread_rng());

        let mut total_loss = 0.0;
        for batch in order.chunks(batch_size) {
            total_loss += self.train_batch(&data.select(batch), learning_rate)?;
        }
        Ok(total_loss / data.rows as f32)
    }

    /// Scores every output column of a data sheet's rows, output node by output node.
    ///
    /// # Errors
    /// * The rows cannot be encoded or scored, see `evaluate_encoded`.
    pub fn evaluate(&self, data: &DataSheet) -> anyhow::Result<Vec<ColumnScore>> {
        self.evaluate_encoded(&self.encode(data)?)
    }

    /// Scores every output column of encoded rows, output node by output node.
    ///
    /// # Errors
    /// * `data` has no rows or is missing an output node's targets.
    /// * A node fails to run or an output node cannot score its outputs.
    pub fn evaluate_encoded(&self, data: &EncodedGraphSheet) -> anyhow::Result<Vec<ColumnScore>> {
        anyhow::ensure!(data.rows > 0, "no rows to evaluate");

        let outputs = self.forward(&data.inputs)?;
        let mut scores = Vec::new();
        for id in &self.output_nodes {
            let targets = data
                .targets
                .get(id)
                .with_context(|| format!("no targets for {}", self.describe(id)))?;
            let node_scores = self
                .output_node(id)?
                .evaluate(&views(node_outputs(&outputs, id)?), targets.view())
                .with_context(|| format!("failed to score {}", self.describe(id)))?;
            scores.extend(node_scores);
        }
        Ok(scores)
    }

    /// Runs one batch forward and backward, then steps every node.  Gives the batch's summed loss.
    fn train_batch(&mut self, batch: &EncodedGraphSheet, learning_rate: f32) -> anyhow::Result<f32> {
        let outputs = self.forward(&batch.inputs)?;

        // every output node scores its outputs against the expected values
        let mut loss = 0.0;
        let mut grads = NodeOutputs::with_capacity(self.nodes.len());
        for id in &self.output_nodes {
            let targets = batch
                .targets
                .get(id)
                .with_context(|| format!("no targets for {}", self.describe(id)))?;
            let (node_loss, node_grads) = self
                .output_node(id)?
                .output_loss(&views(node_outputs(&outputs, id)?), targets.view())
                .with_context(|| format!("failed to score {}", self.describe(id)))?;
            loss += node_loss;
            grads.insert(*id, node_grads);
        }

        // backward in reverse run order, so every gradient reaching a node is summed before it runs
        for id in self.order.iter().rev() {
            let own_outputs = node_outputs(&outputs, id)?;

            // output ports nothing trains from get a zero gradient
            let mut grad = grads
                .remove(id)
                .unwrap_or_default();
            for (port, output) in own_outputs {
                grad.entry(*port).or_insert_with(|| Array2::zeros(output.raw_dim()));
            }

            let node = self
                .nodes
                .get_mut(id)
                .with_context(|| format!("node {id} is missing"))?;
            let input_grads = node.node
                .backward(&port_inputs(&node.inputs, &outputs)?, &views(own_outputs), &views(&grad))
                .with_context(|| format!("backward pass failed at {}", node.describe(*id)))?;

            // hand each input port's gradient to the output port feeding it, summing where one
            // output port feeds several input ports
            let mut input_grads = input_grads
                .into_iter()
                .collect::<Vec<_>>();
            input_grads.sort_by_key(|(port, _)| *port);
            for (port, input_grad) in input_grads {
                let source = node.inputs
                    .get(port)
                    .with_context(|| format!("{} gave a gradient for unknown input port {port}", node.describe(*id)))?;
                let source_grads = grads.entry(source.node).or_default();
                match source_grads.get_mut(source.port) {
                    Some(total) => *total += &input_grad,
                    None => { source_grads.insert(source.port, input_grad); }
                }
            }
        }

        // step every node once per batch
        let n = batch.rows as f32;
        for (id, node) in &mut self.nodes {
            node.node
                .training_step(learning_rate, n)
                .with_context(|| format!("failed to step {}", node.describe(*id)))?;
        }
        Ok(loss)
    }

    /// Encodes data sheet rows for every input node.
    fn encode_inputs(&self, rows: &[&[DataStorage]]) -> anyhow::Result<NodeOutputs> {
        let mut inputs = NodeOutputs::with_capacity(self.input_nodes.len());
        for id in &self.input_nodes {
            let encoded = self
                .input_node(id)?
                .encode_inputs(rows)
                .with_context(|| format!("failed to encode inputs for {}", self.describe(id)))?;
            inputs.insert(*id, encoded);
        }
        Ok(inputs)
    }

    /// Runs encoded inputs through the graph in run order and gives every node's output ports.
    fn forward(&self, inputs: &NodeOutputs) -> anyhow::Result<NodeOutputs> {
        let mut outputs = NodeOutputs::with_capacity(self.nodes.len());
        for id in &self.order {
            let ports = match inputs.get(id) {
                Some(encoded) => encoded.clone(),
                None => {
                    let node = self.node(id)?;
                    node.node
                        .forward(&port_inputs(&node.inputs, &outputs)?)
                        .with_context(|| format!("forward pass failed at {}", self.describe(id)))?
                }
            };
            outputs.insert(*id, ports);
        }
        Ok(outputs)
    }

    /// A readable name for a node, such as `Weights node "hidden"`, used in errors.
    pub fn describe(&self, id: &Uuid) -> String {
        match self.nodes.get(id) {
            Some(node) => node.describe(*id),
            None => format!("missing node {id}")
        }
    }

    /// The node with the given ID.
    fn node(&self, id: &Uuid) -> anyhow::Result<&GraphNode> {
        self.nodes
            .get(id)
            .with_context(|| format!("node {id} is missing"))
    }

    /// The input node with the given ID.
    fn input_node(&self, id: &Uuid) -> anyhow::Result<&dyn InputNode> {
        self.node(id)?
            .node
            .as_input_node()
            .with_context(|| format!("{} is not an input node", self.describe(id)))
    }

    /// The output node with the given ID.
    fn output_node(&self, id: &Uuid) -> anyhow::Result<&dyn OutputNode> {
        self.node(id)?
            .node
            .as_output_node()
            .with_context(|| format!("{} is not an output node", self.describe(id)))
    }
}

/// A node's output ports from a batch's outputs.
fn node_outputs<'a>(outputs: &'a NodeOutputs, id: &Uuid) -> anyhow::Result<&'a PortArrays> {
    outputs
        .get(id)
        .with_context(|| format!("node {id} was not run before it was needed"))
}

/// Views of every array of a node's ports.
fn views(ports: &PortArrays) -> HashMap<&'static str, ArrayView2<'_, f32>> {
    ports
        .iter()
        .map(|(port, array)| (*port, array.view()))
        .collect()
}

/// Views of the output ports feeding each of a node's input ports.
fn port_inputs<'a>(
    sources: &HashMap<&'static str, ModelPort>,
    outputs: &'a NodeOutputs
) -> anyhow::Result<HashMap<&'static str, ArrayView2<'a, f32>>> {
    sources
        .iter()
        .map(|(port, source)| {
            let array = node_outputs(outputs, &source.node)?
                .get(source.port)
                .with_context(|| format!("node {} has no output port {}", source.node, source.port))?;
            Ok((*port, array.view()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::{
        data::{DataType, DesignSchema, SchemaEntry},
        designer::ModelDesigner,
        graph::designer::{GraphDesigner, tests::{hidden_layer_graph, sheet}},
        layers::{input_schema::InputSchema, output_schema::OutputSchema, weights::Weights}
    };

    /// The hidden layer graph built from the test sheet, trained for a few epochs.
    fn trained_model() -> anyhow::Result<(GraphModel, DataSheet)> {
        let sheet = sheet()?;
        let (mut designer, ids) = hidden_layer_graph()?;
        designer.set_label(ids[2], Some("relu".into()))?;
        let mut model = designer.build(&sheet)?;

        let encoded = model.encode(&sheet)?;
        for _ in 0 .. 20 {
            model.train_encoded(&encoded, 0.05, 4)?;
        }
        Ok((model, sheet))
    }

    #[test]
    fn trained_models_are_the_same_after_loading() -> anyhow::Result<()> {
        let (model, sheet) = trained_model()?;

        let saved = model.serialize()?;
        let loaded = GraphModel::deserialize(&saved)?;

        assert_eq!(loaded.serialize()?, saved);
        assert_eq!(loaded.order(), model.order());
        assert_eq!(loaded.evaluate(&sheet)?, model.evaluate(&sheet)?);
        for row in sheet.iter() {
            assert_eq!(loaded.predict(row)?, model.predict(row)?);
        }
        Ok(())
    }

    #[test]
    fn labels_and_node_types_survive_loading() -> anyhow::Result<()> {
        let (model, _) = trained_model()?;

        let loaded = GraphModel::deserialize(&model.serialize()?)?;

        for id in model.order() {
            assert_eq!(loaded.describe(id), model.describe(id));
        }
        assert!(loaded.order().iter().any(|id| loaded.describe(id) == "ZeroNegative node \"relu\""));
        Ok(())
    }

    #[test]
    fn loaded_models_keep_training() -> anyhow::Result<()> {
        let (model, sheet) = trained_model()?;
        let mut loaded = GraphModel::deserialize(&model.serialize()?)?;

        let loss = loaded.train(&sheet, 0.05, 4)?;

        assert!(loss.is_finite());
        Ok(())
    }

    #[test]
    fn old_layer_models_are_rejected_clearly() -> anyhow::Result<()> {
        let mut designer = ModelDesigner::new()
            .add_layer(InputSchema::new())?
            .add_layer(Weights::random(2, 0.0))?
            .add_layer(OutputSchema::new())?;
        let sheet = sheet()?;
        designer.set_schema(DesignSchema {
            inputs: vec![SchemaEntry { name: "x".into(), data_type: DataType::Decimal }],
            outputs: vec![SchemaEntry { name: "label".into(), data_type: DataType::Enum }]
        });
        let old = serde_json::to_string(&designer.build(&sheet)?)?;

        let error = GraphModel::deserialize(&old).expect_err("old layer model loaded as a graph");

        assert!(format!("{error:#}").contains("old layer based"), "{error:#}");
        Ok(())
    }

    #[test]
    fn newer_versions_are_rejected() -> anyhow::Result<()> {
        let (model, _) = trained_model()?;
        let mut saved = serde_json::from_str::<Value>(&model.serialize()?)?;
        saved["version"] = (MODEL_VERSION + 1).into();

        let error = GraphModel::deserialize(&saved.to_string()).expect_err("newer version loaded");

        assert!(format!("{error:#}").contains(&format!("version {}", MODEL_VERSION + 1)), "{error:#}");
        Ok(())
    }

    #[test]
    fn designs_are_not_models() -> anyhow::Result<()> {
        let (designer, _) = hidden_layer_graph()?;

        let error = GraphModel::deserialize(&designer.serialize()?).expect_err("design loaded as a model");

        assert!(format!("{error:#}").contains("tutor-graph-designer"), "{error:#}");
        Ok(())
    }

    #[test]
    fn run_orders_with_a_node_before_its_inputs_are_rejected() -> anyhow::Result<()> {
        let (model, _) = trained_model()?;
        let mut saved = serde_json::from_str::<Value>(&model.serialize()?)?;
        let order = saved["order"]
            .as_array_mut()
            .context("saved order is not a list")?;
        order.swap(0, 1);

        let error = GraphModel::deserialize(&saved.to_string()).expect_err("out of order model loaded");

        assert!(format!("{error:#}").contains("does not run before it"), "{error:#}");
        Ok(())
    }

    #[test]
    fn nodes_missing_from_the_run_order_are_rejected() -> anyhow::Result<()> {
        let (model, _) = trained_model()?;
        let mut saved = serde_json::from_str::<Value>(&model.serialize()?)?;
        saved["order"]
            .as_array_mut()
            .context("saved order is not a list")?
            .pop();

        assert!(GraphModel::deserialize(&saved.to_string()).is_err());
        Ok(())
    }

    #[test]
    fn designs_round_trip_and_still_build() -> anyhow::Result<()> {
        let (mut designer, ids) = hidden_layer_graph()?;
        designer.set_label(ids[1], Some("hidden".into()))?;

        let saved = designer.serialize()?;
        let mut loaded = GraphDesigner::deserialize(&saved)?;

        assert_eq!(loaded.serialize()?, saved);
        assert_eq!(loaded.describe(ids[1]), "Weights node \"hidden\"");
        loaded.build(&sheet()?)?;

        // nodes added after loading rank after every loaded node
        let added = loaded.add_node("Weights")?;
        let highest_loaded = ids
            .iter()
            .map(|id| loaded.nodes()[id].rank())
            .max();
        assert!(Some(loaded.nodes()[&added].rank()) > highest_loaded);
        Ok(())
    }

    #[test]
    fn designs_with_unregistered_node_types_are_rejected() -> anyhow::Result<()> {
        let (designer, ids) = hidden_layer_graph()?;
        let mut saved = serde_json::from_str::<Value>(&designer.serialize()?)?;
        saved["nodes"][ids[2].to_string()]["node_type"] = "NotANode".into();

        let error = GraphDesigner::deserialize(&saved.to_string()).expect_err("unknown node type loaded");

        assert!(format!("{error:#}").contains("no node type named NotANode"), "{error:#}");
        Ok(())
    }
}
