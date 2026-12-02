//! The nodes a [`GraphModel`](crate::graph::model::GraphModel) is built from.  Each node type
//! implements [`ModelNode`] to run and [`ModelNodeConstructor`] to be listed and created, and is
//! registered with a [`NodeType`](registry::NodeType).

use std::fmt::Debug;

use ahash::HashMap;
use anyhow::Context;
use derive_more::Constructor;
use getset::Getters;
use ndarray::{Array2, ArrayView2};

use crate::{data::{DataSheet, DataStorage}, nodes::{inputs::InputNode, outputs::OutputNode}};

pub mod input_schema;
pub mod inputs;
pub mod output_schema;
pub mod outputs;
pub mod registry;
pub mod weights;
pub mod zero_neg;

/// Name of the one input port of single input nodes.
pub const INPUT_PORT: &str = "input";

/// Name of the one output port of single output nodes.
pub const OUTPUT_PORT: &str = "output";

/// How wide an input port is.
///
/// Variants:
/// * Inherited: As wide as the output port feeding it.
/// * Static: A fixed width, checked against the output port feeding it when a graph is built.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum InputSize {
    Inherited,
    Static(usize)
}

/// A setting a node type takes, listed by `ModelNodeConstructor::available_params`.
///
/// Fields:
/// * display_name: The name shown to users, such as in the model editor.
/// * default_data: The value used when the setting is not changed.
#[derive(Debug, Clone, Getters, Constructor)]
pub struct AvailableParam {
    #[getset(get = "pub")]
    display_name: String,
    #[getset(get = "pub")]
    default_data: DataStorage
}

/// An input port a node type has, listed by `ModelNodeConstructor::inputs`.
///
/// Fields:
/// * display_name: The name shown to users, such as in the model editor.
/// * size: How wide the port is.
#[derive(Debug, Clone, Getters, Constructor)]
pub struct AvailableInput {
    #[getset(get = "pub")]
    display_name: String,
    #[getset(get = "pub")]
    size: InputSize
}

/// An output port a node type has, listed by `ModelNodeConstructor::outputs`.
///
/// Fields:
/// * display_name: The name shown to users, such as in the model editor.
/// * size: How wide the port is, 0 if it is only known once the node is created.
#[derive(Debug, Clone, Getters, Constructor)]
pub struct AvailableOutput {
    #[getset(get = "pub")]
    display_name: String,
    #[getset(get = "pub")]
    size: usize
}

/// A node's settings, keyed by param name.
pub type Params = HashMap<&'static str, DataStorage>;

/// The width of each input port, keyed by port name.
pub type PortSizes = HashMap<&'static str, usize>;

/// Lists a node type's settings and ports and creates nodes of it, used by
/// [`NodeType`](registry::NodeType) so a [`GraphDesigner`](crate::graph::designer::GraphDesigner)
/// can offer, check, and build the node type without knowing it.
pub trait ModelNodeConstructor: ModelNode {

    /// Every setting the node type takes, keyed by param name.
    fn available_params() -> HashMap<&'static str, AvailableParam>;

    /// Every input port a node with `params` has, keyed by port name.
    fn inputs(
        params: &HashMap<&'static str, DataStorage>
    ) -> anyhow::Result<HashMap<&'static str, AvailableInput>>;

    /// Every output port a node with `params` has, keyed by port name, sized from the widths
    /// of the output ports feeding its input ports.
    fn outputs(
        params:& HashMap<&'static str, DataStorage>,
        prev_layer_sizes: &HashMap<&'static str, usize>
    ) -> anyhow::Result<HashMap<&'static str, AvailableOutput>>;

    /// Creates a node from its params, fitted to the sample data and sized from the widths of
    /// the output ports feeding its input ports.
    fn new(
        sample_data: &DataSheet,
        params: &HashMap<&'static str, DataStorage>,
        prev_layer_sizes: &HashMap<&'static str, usize>
    ) -> anyhow::Result<Self> where Self: Sized;
}

/// One step of a [`GraphModel`](crate::graph::model::GraphModel), turning the arrays on its
/// input ports into arrays on its output ports, one row per data sheet row.  Saved by typetag
/// under its node type's name.
#[typetag::serde(tag = "type")]
pub trait ModelNode: Debug + Send {
    /// Runs a batch through the node, giving every output port's array keyed by port.
    fn forward(
        &self,
        inputs: &HashMap<&'static str, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<&'static str, Array2<f32>>>;

    /// Adds the batch's gradients to any running totals and gives dLoss/dInput for every input
    /// port, keyed by port.  `inputs` and `outputs` are those of the forward pass, and
    /// `output_gradient` holds dLoss/dOutput for every output port.
    fn backward(
        &mut self,
        inputs: &HashMap<&'static str, ArrayView2<f32>>,
        outputs: &HashMap<&'static str, ArrayView2<f32>>,
        output_gradient: &HashMap<&'static str, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<&'static str, Array2<f32>>>;

    /// Steps any learned values against the gradient totals at the end of a batch of `n` rows.
    /// Does nothing by default.
    fn training_step(
        &mut self,
        _learning_rate: f32,
        _n: f32
    ) -> anyhow::Result<()> {
        Ok(())
    }

    /// The width of each output port.  Known once the node is created, so building a graph reads
    /// it to size the nodes this one feeds, even when the width depends on the sample data.
    fn output_sizes(&self) -> PortSizes;

    /// This node as an [`InputNode`] if it reads data sheet rows, `None` by default.
    fn as_input_node(&self) -> Option<&dyn InputNode> { None }

    /// This node as an [`OutputNode`] if it predicts data sheet columns, `None` by default.
    fn as_output_node(&self) -> Option<&dyn OutputNode> { None }
}

/// The value of `name` in a map keyed by port.
pub(crate) fn port<'a, T>(ports: &'a HashMap<&'static str, T>, name: &str) -> anyhow::Result<&'a T> {
    ports
        .get(name)
        .with_context(|| format!("no value given for port {name}"))
}

/// A map keyed by port holding only `value` under `name`.
pub(crate) fn single_port<T>(name: &'static str, value: T) -> HashMap<&'static str, T> {
    [(name, value)]
        .into_iter()
        .collect()
}
