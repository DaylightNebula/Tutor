use ahash::{HashMap, HashMapExt};
use anyhow::Context;
use getset::Getters;
use ndarray::{Array2, ArrayView2, Axis};
use rand::seq::SliceRandom;
use uuid::Uuid;

use crate::{
    data::{DataSheet, DataStorage},
    model::ColumnScore,
    nodes::{ModelNode, inputs::InputNode, outputs::OutputNode}
};

/// A trainable graph of [`ModelNode`]s, built by a
/// [`GraphDesigner`](crate::graph::designer::GraphDesigner).
///
/// Input nodes encode data sheet rows, every other node runs once the output ports feeding it are
/// filled, and output nodes score and decode their outputs.
///
/// Fields:
/// * nodes: Every node of the graph, keyed by its ID.
/// * order: The node IDs in an order where every node comes after the nodes feeding it.
/// * input_nodes: The IDs of the nodes that read data sheet rows, sorted.
/// * output_nodes: The IDs of the nodes that predict data sheet columns, sorted so their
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
/// * inputs: The output port feeding each of the node's input ports, keyed by input port.
#[derive(Getters, Debug)]
pub struct GraphNode {
    #[getset(get = "pub")]
    node: Box<dyn ModelNode>,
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

/// One node's arrays, keyed by port.
type PortArrays = HashMap<&'static str, Array2<f32>>;

/// Every node's output ports for one batch, keyed by node ID.
type NodeOutputs = HashMap<Uuid, PortArrays>;

impl GraphNode {
    /// Pairs a created node with the output ports feeding it.
    pub(crate) fn new(node: Box<dyn ModelNode>, inputs: HashMap<&'static str, ModelPort>) -> Self {
        Self { node, inputs }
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
            let mut ids = nodes
                .iter()
                .filter(|(_, node)| is_kind(node.node.as_ref()))
                .map(|(id, _)| *id)
                .collect::<Vec<_>>();
            ids.sort();
            ids
        };
        let input_nodes = find(|node| node.as_input_node().is_some());
        let output_nodes = find(|node| node.as_output_node().is_some());
        anyhow::ensure!(!input_nodes.is_empty(), "graph has no input nodes");
        anyhow::ensure!(!output_nodes.is_empty(), "graph has no output nodes");

        Ok(Self { nodes, order, input_nodes, output_nodes })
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
                .with_context(|| format!("failed to encode targets for node {id}"))?;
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
                .with_context(|| format!("output node {id} gave no prediction for the row"))?;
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
                .with_context(|| format!("no targets for output node {id}"))?;
            let node_scores = self
                .output_node(id)?
                .evaluate(&views(node_outputs(&outputs, id)?), targets.view())
                .with_context(|| format!("failed to score output node {id}"))?;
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
                .with_context(|| format!("no targets for output node {id}"))?;
            let (node_loss, node_grads) = self
                .output_node(id)?
                .output_loss(&views(node_outputs(&outputs, id)?), targets.view())
                .with_context(|| format!("failed to score output node {id}"))?;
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
                .with_context(|| format!("backward pass failed at node {id}"))?;

            // hand each input port's gradient to the output port feeding it, summing where one
            // output port feeds several input ports
            for (port, input_grad) in input_grads {
                let source = node.inputs
                    .get(port)
                    .with_context(|| format!("node {id} gave a gradient for unknown input port {port}"))?;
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
                .with_context(|| format!("failed to step node {id}"))?;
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
                .with_context(|| format!("failed to encode inputs for node {id}"))?;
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
                        .with_context(|| format!("forward pass failed at node {id}"))?
                }
            };
            outputs.insert(*id, ports);
        }
        Ok(outputs)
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
            .with_context(|| format!("node {id} is not an input node"))
    }

    /// The output node with the given ID.
    fn output_node(&self, id: &Uuid) -> anyhow::Result<&dyn OutputNode> {
        self.node(id)?
            .node
            .as_output_node()
            .with_context(|| format!("node {id} is not an output node"))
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
