use std::collections::LinkedList;

use ahash::HashMap;
use anyhow::Context;
use derive_more::{Deref, DerefMut};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rand::seq::SliceRandom;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{
    data::{DataSheet, DataStorage, DataType, Role}, graph::{Graph, design::DesignGraph}, model::{ColumnScore, Evaluation},
    nodes::{InputSize, ModelNode, Params, registry::NodeType}
};

#[derive(Serialize, Deserialize, Clone, Deref, DerefMut)]
pub struct ModelGraph(Graph<Box<dyn ModelNode>, Uuid>);

/// The `(inputs, outputs)` every node saw in a forward pass, keyed by node then port.
pub type ForwardTrace = HashMap<Uuid, (HashMap<Uuid, Array2<f32>>, HashMap<Uuid, Array2<f32>>)>;

impl ModelGraph {
    /// Builds a model graph from a design, keeping every node's ID and link.
    pub fn from_design_graph(design: &DesignGraph, sample_data: &DataSheet) -> anyhow::Result<Self> {
        // gather each node's incoming links as (input port, from node, from output port)
        let mut incoming: HashMap<Uuid, Vec<(Uuid, Uuid, Uuid)>> = HashMap::default();
        for (&from, node) in &design.nodes {
            for (&from_port, &(to, to_port)) in &node.outgoing_links {
                incoming
                    .entry(to)
                    .or_default()
                    .push((to_port, from, from_port));
            }
        }

        // order nodes so every node comes after the nodes feeding it
        let mut waiting_on: HashMap<Uuid, usize> = design.nodes
            .keys()
            .map(|id| (*id, incoming.get(id).map_or(0, Vec::len)))
            .collect();
        let mut ready: Vec<Uuid> = waiting_on
            .iter()
            .filter(|(_, count)| **count == 0)
            .map(|(id, _)| *id)
            .collect();
        let mut order = Vec::with_capacity(design.nodes.len());
        while let Some(id) = ready.pop() {
            order.push(id);
            for &(to, _) in design.nodes[&id].outgoing_links.values() {
                let count = waiting_on
                    .get_mut(&to)
                    .context("a link points to a node missing from the design")?;
                *count -= 1;
                if *count == 0 { ready.push(to) }
            }
        }
        anyhow::ensure!(order.len() == design.nodes.len(), "the design has a cycle");

        // create each node from the widths of the output ports feeding it
        let mut graph = Graph { nodes: HashMap::default(), type_lookup: HashMap::default() };
        let mut output_widths: HashMap<(Uuid, Uuid), usize> = HashMap::default();
        for id in order {
            let design_node = &design.nodes[&id];
            let node_type = NodeType::find(design_node.id())?;
            let params: Params = design_node
                .params()
                .clone();

            // collect input widths, checking them against the node's input ports
            let input_sizes: HashMap<Uuid, usize> = incoming
                .get(&id)
                .into_iter()
                .flatten()
                .map(|&(to_port, from, from_port)| (to_port, output_widths[&(from, from_port)]))
                .collect();
            for (port, input) in (node_type.inputs)(&params)? {
                let width = *input_sizes
                    .get(&port)
                    .with_context(|| format!("input port \"{}\" of a {} node is not linked", input.display_name(), node_type.display_name))?;
                if let InputSize::Static(size) = input.size() {
                    anyhow::ensure!(width == *size, "input port \"{}\" of a {} node takes width {size}, but is fed width {width}", input.display_name(), node_type.display_name);
                }
            }

            // create the node and record its output widths
            let model_node = (node_type.create)(sample_data, &params, &input_sizes)
                .with_context(|| format!("failed to create a {} node", node_type.display_name))?;
            for (port, output) in (node_type.outputs)(&params, &input_sizes)? {
                let width = match *output.size() {

                    // input nodes only know their width once created, so measure the first sample row
                    0 if model_node.as_input_node().is_some() => {
                        let input = model_node
                            .as_input_node()
                            .context("input node stopped being an input node")?;
                        let column_idx = sample_data.column_idx(input.input_name())?;
                        let row = sample_data
                            .iter()
                            .next()
                            .context("no sample data to measure the input width from")?;
                        input.encode_inputs(&row[column_idx])?.len()
                    }

                    // other nodes only know their width once created, so measure a row of zeros
                    0 => {
                        let zeros: HashMap<Uuid, Array2<f32>> = input_sizes
                            .iter()
                            .map(|(port, width)| (*port, Array2::zeros((1, *width))))
                            .collect();
                        let views: HashMap<Uuid, ArrayView2<f32>> = zeros
                            .iter()
                            .map(|(port, values)| (*port, values.view()))
                            .collect();
                        model_node
                            .forward(&views)?
                            .get(&port)
                            .map(|values| values.ncols())
                            .with_context(|| format!("output port \"{}\" of a {} node has no known width", output.display_name(), node_type.display_name))?
                    }
                    width => width
                };
                output_widths.insert((id, port), width);
            }
            graph.insert_id(id, model_node);
        }

        // copy over every link
        for (&from, node) in &design.nodes {
            for (&from_port, &(to, to_port)) in &node.outgoing_links {
                graph.link(from, from_port, to, to_port)?;
            }
        }

        Ok(Self(graph))
    }

    /// Executes a single pass of the forward pass by executing the open actions.
    /// An action is one output flowing to its next inputs, as `(node, output port, values)`.
    ///
    /// `state` holds the values each node has received so far, keyed by node then input port.
    /// Nodes whose inputs are all filled run, queueing their outputs as the next actions.  Output
    /// nodes end the pass, so their outputs replace their inputs in `state` to be decoded.
    ///
    /// If `trace` is given, every node that runs records its `(inputs, outputs)` there, keyed by
    /// node then port, for the backward pass.
    pub fn forward_pass(
        &self,
        state: &mut HashMap<Uuid, HashMap<Uuid, Array2<f32>>>,
        action_queue: &mut LinkedList<(Uuid, Uuid, Array2<f32>)>,
        mut trace: Option<&mut ForwardTrace>
    ) -> anyhow::Result<()> {
        // deliver every open action to the input it is linked to
        let mut touched = Vec::new();
        for (from, from_port, values) in std::mem::take(action_queue) {
            let node = self.0.nodes
                .get(&from)
                .with_context(|| format!("action from node {from}, which is not in the graph"))?;
            let Some(&(to, to_port)) = node.outgoing_links.get(&from_port)
                else { continue };
            state
                .entry(to)
                .or_default()
                .insert(to_port, values);
            touched.push(to);
        }

        // run every node that now has all of its inputs
        for id in touched {
            let node = self.0.nodes
                .get(&id)
                .with_context(|| format!("link to node {id}, which is not in the graph"))?;
            let linked_inputs = self.0.nodes
                .values()
                .flat_map(|other| other.outgoing_links.values())
                .filter(|(to, _)| *to == id)
                .count();
            if state.get(&id).is_none_or(|inputs| inputs.len() < linked_inputs) { continue }

            // the node has fired, so its inputs are no longer needed
            let Some(inputs) = state.remove(&id)
                else { continue };
            let views: HashMap<Uuid, ArrayView2<f32>> = inputs
                .iter()
                .map(|(port, values)| (*port, values.view()))
                .collect();
            let outputs = node
                .forward(&views)
                .with_context(|| format!("forward pass failed at node {id}"))?;
            if node.as_output_node().is_some() {
                state.insert(id, outputs.clone());
            } else {
                for (port, values) in &outputs {
                    action_queue.push_back((id, *port, values.clone()));
                }
            }
            if let Some(trace) = trace.as_deref_mut() {
                trace.insert(id, (inputs, outputs));
            }
        }

        Ok(())
    }

    /// Execute the entire forward pass of the model graph.
    ///
    /// `inputs` holds one row's values keyed by column name.  Returns each output node's
    /// prediction keyed by the output node's ID.
    pub fn forward(&self, inputs: &HashMap<String, DataStorage>) -> anyhow::Result<HashMap<Uuid, DataStorage>> {
        // encode the row through every input node, queueing it on each linked output port
        let mut action_queue = LinkedList::new();
        for (&id, node) in &self.0.nodes {
            let Some(input) = node.as_input_node()
                else { continue };
            let value = inputs
                .get(input.input_name())
                .with_context(|| format!("no value given for input column \"{}\"", input.input_name()))?;
            let encoded = input
                .encode_inputs(value)?
                .insert_axis(Axis(0));
            for &port in node.outgoing_links.keys() {
                action_queue.push_back((id, port, encoded.clone()));
            }
        }

        // pass values through the graph until nothing is left to run
        let mut state = HashMap::default();
        while !action_queue.is_empty() {
            self.forward_pass(&mut state, &mut action_queue, None)?;
        }

        // decode what every output node gave
        let mut predictions = HashMap::default();
        for (&id, node) in &self.0.nodes {
            let Some(output) = node.as_output_node()
                else { continue };
            let given = state
                .get(&id)
                .and_then(|outputs| outputs.values().next())
                .with_context(|| format!("nothing reached output column \"{}\"", output.output_name()))?;
            predictions.insert(id, output.decode_storage(given.view())?);
        }

        Ok(predictions)
    }

    /// Executes a single pass of the backward pass by executing the open actions.
    /// An action is one gradient flowing back out of an input, as `(node, input port, gradient)`.
    ///
    /// `state` holds the gradients each node has received so far, keyed by node then output
    /// port.  Nodes whose linked outputs all have gradients run their backward, adding to their
    /// gradient totals and queueing their input gradients as the next actions.  `trace` is the
    /// `(inputs, outputs)` each node recorded in the forward pass.  Gradients reaching input nodes
    /// are dropped, as input nodes learn nothing.
    pub fn backward_pass(
        &mut self,
        trace: &ForwardTrace,
        state: &mut HashMap<Uuid, HashMap<Uuid, Array2<f32>>>,
        action_queue: &mut LinkedList<(Uuid, Uuid, Array2<f32>)>
    ) -> anyhow::Result<()> {
        // deliver every open action to the output linked to its input
        let mut touched = Vec::new();
        for (to, to_port, gradient) in std::mem::take(action_queue) {
            let Some((from, from_port)) = self.0.nodes
                .iter()
                .find_map(|(from, node)| node.outgoing_links
                    .iter()
                    .find(|(_, link)| **link == (to, to_port))
                    .map(|(from_port, _)| (*from, *from_port)))
                else { continue };

            // input nodes read data sheet rows and learn nothing, so gradients stop there
            if self.0.nodes.get(&from).is_some_and(|node| node.as_input_node().is_some()) { continue }

            let gradients = state
                .entry(from)
                .or_default();
            match gradients.get_mut(&from_port) {
                Some(total) => *total += &gradient,
                None => { gradients.insert(from_port, gradient); }
            }
            touched.push(from);
        }

        // run every node that now has a gradient for each of its linked outputs
        for id in touched {
            let node = self.0.nodes
                .get_mut(&id)
                .with_context(|| format!("link from node {id}, which is not in the graph"))?;
            if state.get(&id).is_none_or(|gradients| gradients.len() < node.outgoing_links.len()) { continue }
            let Some(mut gradients) = state.remove(&id)
                else { continue };
            let (inputs, outputs) = trace
                .get(&id)
                .with_context(|| format!("node {id} has no forward pass recorded"))?;

            // unlinked outputs did not affect the loss, so their gradient is zero
            for (port, values) in outputs {
                gradients
                    .entry(*port)
                    .or_insert_with(|| Array2::zeros(values.raw_dim()));
            }

            let input_views: HashMap<Uuid, ArrayView2<f32>> = inputs
                .iter()
                .map(|(port, values)| (*port, values.view()))
                .collect();
            let output_views: HashMap<Uuid, ArrayView2<f32>> = outputs
                .iter()
                .map(|(port, values)| (*port, values.view()))
                .collect();
            let gradient_views: HashMap<Uuid, ArrayView2<f32>> = gradients
                .iter()
                .map(|(port, values)| (*port, values.view()))
                .collect();
            let input_gradients = node
                .backward(&input_views, &output_views, &gradient_views)
                .with_context(|| format!("backward pass failed at node {id}"))?;
            for (port, gradient) in input_gradients {
                action_queue.push_back((id, port, gradient));
            }
        }

        Ok(())
    }

    /// Execute the entire backward pass of the model graph for one row.
    ///
    /// Runs a forward pass on `inputs`, compares what reaches each output node against its
    /// column in `targets`, and passes the gradients back to every node's gradient totals.  Both
    /// are keyed by column name.  Call each node's `training_step` afterwards to apply the totals.
    ///
    /// Returns the row's loss, half the summed squared miss of every output node's predictions.
    pub fn backward(
        &mut self,
        inputs: &HashMap<String, DataStorage>,
        targets: &HashMap<String, DataStorage>
    ) -> anyhow::Result<f32> {
        // encode the row through every input node, queueing it on each linked output port
        let mut action_queue = LinkedList::new();
        for (&id, node) in &self.0.nodes {
            let Some(input) = node.as_input_node()
                else { continue };
            let value = inputs
                .get(input.input_name())
                .with_context(|| format!("no value given for input column \"{}\"", input.input_name()))?;
            let encoded = input
                .encode_inputs(value)?
                .insert_axis(Axis(0));
            for &port in node.outgoing_links.keys() {
                action_queue.push_back((id, port, encoded.clone()));
            }
        }

        // run the forward pass, recording what every node saw
        let mut forward_state = HashMap::default();
        let mut trace = HashMap::default();
        while !action_queue.is_empty() {
            self.forward_pass(&mut forward_state, &mut action_queue, Some(&mut trace))?;
        }

        // start each output node's backward from the miss between its predictions and its target
        let output_ids: Vec<Uuid> = self.0.nodes
            .iter()
            .filter(|(_, node)| node.as_output_node().is_some())
            .map(|(id, _)| *id)
            .collect();
        let mut loss = 0.0;
        for id in output_ids {
            let (inputs, outputs) = trace
                .get(&id)
                .with_context(|| format!("nothing reached output node {id}"))?;
            let node = self.0.nodes
                .get_mut(&id)
                .with_context(|| format!("output node {id} is not in the graph"))?;
            let output = node
                .as_output_node()
                .with_context(|| format!("node {id} is not an output node"))?;
            let target = targets
                .get(output.output_name())
                .with_context(|| format!("no target given for output column \"{}\"", output.output_name()))?;
            let target = Array1::from_vec(output.encode_storage(target.clone())?).insert_axis(Axis(0));
            let gradients: HashMap<Uuid, Array2<f32>> = outputs
                .iter()
                .map(|(port, values)| (*port, values - &target))
                .collect();
            loss += gradients
                .values()
                .map(|miss| 0.5 * miss.mapv(|value| value * value).sum())
                .sum::<f32>();

            let input_views: HashMap<Uuid, ArrayView2<f32>> = inputs
                .iter()
                .map(|(port, values)| (*port, values.view()))
                .collect();
            let output_views: HashMap<Uuid, ArrayView2<f32>> = outputs
                .iter()
                .map(|(port, values)| (*port, values.view()))
                .collect();
            let gradient_views: HashMap<Uuid, ArrayView2<f32>> = gradients
                .iter()
                .map(|(port, values)| (*port, values.view()))
                .collect();
            let input_gradients = node
                .backward(&input_views, &output_views, &gradient_views)
                .with_context(|| format!("backward pass failed at output node {id}"))?;
            for (port, gradient) in input_gradients {
                action_queue.push_back((id, port, gradient));
            }
        }

        // pass gradients back through the graph until nothing is left to run
        let mut backward_state = HashMap::default();
        while !action_queue.is_empty() {
            self.backward_pass(&trace, &mut backward_state, &mut action_queue)?;
        }

        Ok(loss)
    }

    /// Trains on every row of `data` once, in a random order, stepping every node after each
    /// batch of `batch_size` rows.  Returns the average loss per row, see `backward`.
    pub fn train_epoch(&mut self, data: &DataSheet, learning_rate: f32, batch_size: usize) -> anyhow::Result<f32> {
        anyhow::ensure!(batch_size > 0, "batch size must be at least 1");

        // split every row into its input and target values, keyed by column name
        let roles: HashMap<&String, Role> = data
            .schema()
            .iter()
            .map(|(name, (_, role))| (name, *role))
            .collect();
        let mut rows = Vec::new();
        for row in data.iter() {
            let mut inputs = HashMap::default();
            let mut targets = HashMap::default();
            for (idx, value) in row.iter().enumerate() {
                let name = data.column_name(idx)?;
                match roles.get(&name) {
                    Some(Role::Input) => { inputs.insert(name, value.clone()); }
                    Some(Role::Output) => { targets.insert(name, value.clone()); }
                    None => anyhow::bail!("column {name} is not in the schema")
                }
            }
            rows.push((inputs, targets));
        }
        anyhow::ensure!(!rows.is_empty(), "no rows to train on");
        rows.shuffle(&mut rand::thread_rng());

        // pass every batch back, then step every node against its gradient totals
        let mut total_loss = 0.0;
        for batch in rows.chunks(batch_size) {
            for (inputs, targets) in batch {
                total_loss += self.backward(inputs, targets)?;
            }
            for node in self.0.nodes.values_mut() {
                node.training_step(learning_rate, batch.len() as f32)?;
            }
        }

        Ok(total_loss / rows.len() as f32)
    }

    /// Scores how well this model predicts each output column of `data`'s rows: the accuracy of
    /// enum columns, and the mean absolute error in the column's units of numeric ones.  Columns
    /// are listed by name.
    pub fn evaluate(&self, data: &DataSheet) -> anyhow::Result<Evaluation> {
        let columns: HashMap<&String, (DataType, Role)> = data
            .schema()
            .iter()
            .map(|(name, column)| (name, *column))
            .collect();

        // add up every output column's hits or misses over the rows
        let mut totals: HashMap<String, (DataType, f32)> = HashMap::default();
        let mut rows = 0;
        for row in data.iter() {
            let mut inputs = HashMap::default();
            let mut targets = HashMap::default();
            for (idx, value) in row.iter().enumerate() {
                let name = data.column_name(idx)?;
                match columns.get(&name) {
                    Some((_, Role::Input)) => { inputs.insert(name, value.clone()); }
                    Some((_, Role::Output)) => { targets.insert(name, value.clone()); }
                    None => anyhow::bail!("column {name} is not in the schema")
                }
            }

            for (id, prediction) in self.forward(&inputs)? {
                let name = self.0.nodes
                    .get(&id)
                    .and_then(|node| node.as_output_node())
                    .with_context(|| format!("output node {id} is not in the graph"))?
                    .output_name()
                    .to_string();
                let target = targets
                    .get(&name)
                    .with_context(|| format!("no target for output column {name}"))?;
                let (data_type, _) = columns
                    .get(&name)
                    .with_context(|| format!("column {name} is not in the schema"))?;
                let score = match (prediction, target) {
                    (DataStorage::Enum(predicted), DataStorage::Enum(expected)) => if predicted == *expected { 1.0 } else { 0.0 },
                    (DataStorage::Decimal(predicted), DataStorage::Decimal(expected)) => (predicted - expected).abs(),
                    (DataStorage::Integer(predicted), DataStorage::Integer(expected)) => (predicted - expected).abs() as f32,
                    (prediction, target) => anyhow::bail!("cannot score {prediction:?} against {target:?} for column {name}")
                };
                totals
                    .entry(name)
                    .or_insert((*data_type, 0.0))
                    .1 += score;
            }
            rows += 1;
        }
        anyhow::ensure!(rows > 0, "no rows to evaluate");

        // average every column's total, listed by name
        let mut scores: Vec<(String, (DataType, f32))> = totals
            .into_iter()
            .collect();
        scores.sort_by(|a, b| a.0.cmp(&b.0));
        let scores = scores
            .into_iter()
            .map(|(column, (data_type, total))| match data_type {
                DataType::Enum => ColumnScore::Accuracy { column, accuracy: total / rows as f32 },
                _ => ColumnScore::MeanAbsoluteError { column, error: total / rows as f32 }
            })
            .collect();
        Ok(Evaluation::new(scores))
    }
}
