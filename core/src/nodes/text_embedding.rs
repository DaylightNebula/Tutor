use ahash::HashMap;
use anyhow::Context;
use derive_more::Constructor;
use getset::CopyGetters;
use ndarray::{Array2, ArrayView2, s};
use ndarray_rand::RandomExt;
use rand::distributions::Uniform;
use serde::{Deserialize, Serialize};
use uuid::{Uuid, uuid};

use crate::{data::DataSheet, graph::{GraphNodeType, GraphNodeTypeId}, nodes::{ModelNode, ModelNodeBuilder}};

pub const ID: Uuid     = uuid!("e4994f7b-559b-443f-90c0-79d7cd3758d0");
pub const MASK: Uuid   = uuid!("aa3fd52d-fb74-4e07-94c6-619e7389b7fc");
pub const INPUT: Uuid  = uuid!("ad0960ea-a075-49ac-8598-ff6f61e5ef92");
pub const OUTPUT: Uuid = uuid!("a38688c3-6e25-4153-bc90-ca1fd33f7f58");
pub const PAD: usize = 0;

/// Builds an `EmbeddingNode` that looks up a learned vector for every token ID
#[derive(Constructor, CopyGetters, Debug, Clone, Serialize, Deserialize)]
pub struct TextEmbedding {
    #[getset(get_copy = "pub")]
    vocab: usize,
    #[getset(get_copy = "pub")]
    width: usize,
    #[getset(get_copy = "pub")]
    decay: f32,
    #[getset(get_copy = "pub")]
    input: (Uuid, Uuid)
}

impl TextEmbedding {
    pub fn pad() -> usize { PAD }
    pub fn mask() -> Uuid { MASK }
    pub fn output() -> Uuid { OUTPUT }
}

#[typetag::serde]
impl ModelNodeBuilder for TextEmbedding {
    fn clone_box(&self) -> Box<dyn ModelNodeBuilder> { Box::new(self.clone()) }
    fn inputs(&self) -> Vec<(Uuid, (Uuid, Uuid))> { vec![(INPUT, self.input())] }

    fn build(
        &self,
        _sample_data: &DataSheet,
        input_layer_sizes: &HashMap<Uuid, usize>
    ) -> anyhow::Result<Box<dyn ModelNode>> {
        // the converter gives the IDs then a mask of the same length
        let seq_len = *input_layer_sizes.get(&INPUT).context("Input size missing")? / 2;

        // small random vectors, with the padding row held at zero
        let scale = 1.0 / (self.width as f32).sqrt();
        let mut table = Array2::random((self.vocab, self.width), Uniform::new(-scale, scale));
        table.row_mut(PAD).fill(0.0);

        Ok(Box::new(TextEmbeddingNode {
            table,
            seq_len,
            weight_decay: self.decay,
            training_info: None
        }))
    }
}

/// Turn a row of token IDs into vectors side by side
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TextEmbeddingNode {
    table: Array2<f32>,
    seq_len: usize,
    weight_decay: f32,
    #[serde(skip)]
    training_info: Option<TextEmbeddingTrainingInfo>
}

/// Gradient totals for `TextEmbeddingNode`
#[derive(Clone, Debug)]
pub struct TextEmbeddingTrainingInfo {
    gradient: Array2<f32>,
    touched: Vec<usize>
}

impl GraphNodeType for TextEmbeddingNode {
    fn type_id() -> Uuid { ID }
}

impl GraphNodeTypeId for TextEmbeddingNode {
    fn get_type_id(&self) -> Uuid { ID }
}

#[typetag::serde(name = "TextEmbedding")]
impl ModelNode for TextEmbeddingNode {
    fn forward(
        &self,
        inputs: &HashMap<Uuid, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<Uuid, Array2<f32>>> {
        let ids = inputs.get(&INPUT).context("Missing inputs")?;
        let ids = ids.slice(s![.., .. self.seq_len]);
        let width = self.table.ncols();

        // use internal table to transform inputs into vectors output and mask output.
        let mut vectors = Array2::zeros((ids.nrows(), self.seq_len * width));
        let mut mask = Array2::zeros((ids.nrows(), self.seq_len));
        for ((row, position), value) in ids.indexed_iter() {
            let id = f32_to_token(*value);
            vectors
                .slice_mut(s![row, position * width .. (position + 1) * width])
                .assign(&self.table.row(id));
            mask[[row, position]] = if id == PAD { 0.0 } else { 1.0 };
        }

        Ok([(OUTPUT, vectors), (MASK, mask)].into_iter().collect())
    }

    fn backward(
        &mut self,
        inputs: &HashMap<Uuid, ArrayView2<f32>>,
        _outputs: &HashMap<Uuid, ArrayView2<f32>>,
        output_gradient: &HashMap<Uuid, ArrayView2<f32>>
    ) -> anyhow::Result<HashMap<Uuid, Array2<f32>>> {
        let ids = inputs.get(&INPUT).context("Missing inputs")?;
        let gradients = output_gradient.get(&OUTPUT).context("Missing output gradients")?;
        let width = self.table.ncols();

        // work table backwards, find training result, then return gradient for previous node.
        let ids: Vec<((usize, usize), usize)> = ids
            .slice(s![.., .. self.seq_len])
            .indexed_iter()
            .map(|(index, value)| Ok((index, f32_to_token(*value))))
            .collect::<anyhow::Result<_>>()?;
        let info = self.training_info
            .get_or_insert_with(|| TextEmbeddingTrainingInfo {
                gradient: Array2::zeros(self.table.raw_dim()),
                touched: Vec::new()
            });
        for ((row, position), id) in ids {
            if id == PAD { continue }
            let mut total = info.gradient.row_mut(id);
            total += &gradients.slice(s![row, position * width .. (position + 1) * width]);
            info.touched.push(id);
        }

        Ok([(INPUT, Array2::zeros((gradients.nrows(), 2 * self.seq_len)))].into_iter().collect())
    }

    fn training_step(
        &mut self,
        learning_rate: f32,
        n: f32
    ) -> anyhow::Result<()> {
        let Some(info) = self.training_info.as_mut() else { return Ok(()) };
        info.touched.sort_unstable();
        info.touched.dedup();

        for &id in &info.touched {
            let gradient = info.gradient.row(id);
            self.table
                .row_mut(id)
                .zip_mut_with(&gradient, |weight, gradient| {
                    *weight -= learning_rate * (gradient / n + self.weight_decay * *weight);
                });
            info.gradient.row_mut(id).fill(0.0);
        }
        info.touched.clear();
        Ok(())
    }

    fn clone_box(&self) -> Box<dyn ModelNode> { Box::new(self.clone()) }
}

#[allow(unused)] fn f32_to_token(value: f32) -> usize { value as usize }
#[allow(unused)] fn token_to_f32(token: usize) -> f32 { token as f32 }
