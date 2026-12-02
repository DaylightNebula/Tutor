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

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum InputSize {
    Inherited,
    Static(usize)
}

#[derive(Debug, Clone, Getters, Constructor)]
pub struct AvailableParam {
    #[getset(get = "pub")]
    display_name: String,
    #[getset(get = "pub")]
    default_data: DataStorage
}

#[derive(Debug, Clone, Getters, Constructor)]
pub struct AvailableInput {
    #[getset(get = "pub")]
    display_name: String,
    #[getset(get = "pub")]
    size: InputSize
}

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

pub trait ModelNodeConstructor: ModelNode {

    fn available_params() -> HashMap<&'static str, AvailableParam>;

    fn inputs(
        params: &HashMap<&'static str, DataStorage>
    ) -> anyhow::Result<HashMap<&'static str, AvailableInput>>;

    fn outputs(
        params:& HashMap<&'static str, DataStorage>,
        prev_layer_sizes: &HashMap<&'static str, usize>
    ) -> anyhow::Result<HashMap<&'static str, AvailableOutput>>;

    fn new(
        sample_data: &DataSheet,
        params: &HashMap<&'static str, DataStorage>,
        prev_layer_sizes: &HashMap<&'static str, usize>
    ) -> anyhow::Result<Self> where Self: Sized;
}

#[typetag::serde(tag = "type")]
pub trait ModelNode: Debug + Send {
    fn forward(
        &self,
        inputs: &HashMap<&'static str, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<&'static str, Array2<f32>>>;

    fn backward(
        &mut self,
        inputs: &HashMap<&'static str, ArrayView2<f32>>,
        outputs: &HashMap<&'static str, ArrayView2<f32>>,
        output_gradient: &HashMap<&'static str, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<&'static str, Array2<f32>>>;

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
