# A small GPT in tutor

This is a design for a small GPT-style language model (a decoder-only transformer) that runs on
tutor's existing `Layer` trait and `Model` graph. Nothing here is implemented yet. The code
blocks are proposed implementations, written to drop into `core/src/layers/`.

## Contents

1. [The architecture](#1-the-architecture)
2. [Fitting sequences into `Layer`](#2-fitting-sequences-into-layer)
3. [Prerequisites outside the layers](#3-prerequisites-outside-the-layers)
4. [Layer implementations](#4-layer-implementations)
5. [Wiring the model](#5-wiring-the-model)
6. [Generating text](#6-generating-text)
7. [Testing](#7-testing)
8. [Later improvements](#8-later-improvements)

## 1. The architecture

GPT reads a sequence of tokens and, at every position, predicts the token that comes next.

```mermaid
flowchart TD
    text["text: &quot;the cat sat&quot;"] --> tokenize["TextInput<br/>bytes → ids<br/>(seq)"]
    tokenize --> embed["TokenEmbedding<br/>id → vector<br/>(seq × d)"]
    embed --> position["PositionEmbedding<br/>+ learned position vectors"]
    position --> x0(("x"))

    subgraph block["Transformer block (repeat L times)"]
        direction TB
        x0 --> ln1["LayerNorm"]
        ln1 --> qkv["TokenWeights → 3d<br/>(Q, K, V)"]
        qkv --> attn["CausalAttention<br/>(heads)"]
        attn --> proj["TokenWeights → d"]
        proj --> add1["Add"]
        x0 -- residual --> add1
        add1 --> h(("h"))
        h --> ln2["LayerNorm"]
        ln2 --> up["TokenWeights → 4d"]
        up --> gelu["Gelu"]
        gelu --> down["TokenWeights → d"]
        down --> add2["Add"]
        h -- residual --> add2
    end

    add2 --> lnf["LayerNorm"]
    lnf --> head["TokenWeights → vocab"]
    head --> out["NextTokenOutput<br/>softmax per position<br/>loss vs ids shifted left"]
```

Each block does two jobs. **Attention** lets every token look back at the tokens before it,
which is the only place where information moves between positions. The **MLP**
(`4d → Gelu → d`) then processes each token on its own. The **residual** `Add`s keep the
original signal flowing, so deep stacks still train.

### Suggested sizes

| Setting | GPT-3 175B | Small tutor model |
|---|---|---|
| vocab | 50,257 (BPE) | 256 (bytes) |
| `seq` (context length) | 2048 | 64 |
| `d` (model width) | 12,288 | 128 |
| heads | 96 | 4 |
| blocks (L) | 96 | 4 |
| parameters | 175B | ~0.9M |

### Shapes through one sequence

| Stage | Shape per sequence | Columns per batch row |
|---|---|---|
| `TextInput` | `seq` ids | `seq` |
| `TokenEmbedding`, `PositionEmbedding` | `seq × d` | `seq·d` |
| `TokenWeights → 3d` | `seq × 3d` | `seq·3d` |
| `CausalAttention` | `seq × d` | `seq·d` |
| `TokenWeights → 4d`, `Gelu` | `seq × 4d` | `seq·4d` |
| `TokenWeights → vocab`, `NextTokenOutput` | `seq × vocab` | `seq·vocab` |

## 2. Fitting sequences into `Layer`

Layers pass `Array2<f32>` batches with one row per data sheet row. A transformer needs a
`seq × d` matrix for each example. The rule this design uses:

> **One batch row is one whole sequence, flattened.** Position `t` and feature `j` live in
> column `t·d + j`.

Each sequence-aware layer reshapes `(rows, seq·d)` to `(rows·seq, d)`, works one token per row,
then reshapes back. `output_size` stays exact, so the model's width checks keep working.

Two things in the existing code already do what a transformer needs:

* **Residual connections** come free from the graph. A node with several inputs gets them joined
  side by side, and the gradient is split back between them. `Add` only has to sum the pieces.
* **Softmax and cross-entropy combine** into `probability − target`, the trick `OutputSchema`
  already uses. `NextTokenOutput` does the same for each position.

The existing `Weights` layer **cannot** be used directly on a flattened row. It would learn a
`(seq·d) × (seq·d)` matrix that mixes every position with every other position, and it wouldn't
share anything across positions. `TokenWeights` wraps `Weights` and applies the same `d × d'`
matrix to every token.

### Shared reshape helpers

`core/src/layers/sequence.rs`

```rust
use ndarray::{Array2, ArrayView2};

/// The width of each token when a row of `row_width` values holds `seq_len` tokens.
pub(crate) fn token_width(row_width: usize, seq_len: usize) -> anyhow::Result<usize> {
    anyhow::ensure!(
        seq_len > 0 && row_width % seq_len == 0,
        "a row of {row_width} values cannot be split into {seq_len} tokens"
    );
    Ok(row_width / seq_len)
}

/// Reshapes a batch of flattened sequences into one row per token of `width` values.
pub(crate) fn to_tokens(batch: ArrayView2<f32>, width: usize) -> anyhow::Result<Array2<f32>> {
    anyhow::ensure!(
        width > 0 && batch.ncols() % width == 0,
        "a row of {} values cannot be split into tokens of {width}", batch.ncols()
    );
    let tokens = batch.nrows() * batch.ncols() / width;
    Ok(batch
        .as_standard_layout()
        .into_owned()
        .into_shape_with_order((tokens, width))?)
}

/// Joins one row per token back into `rows` flattened sequences.
pub(crate) fn to_sequences(tokens: Array2<f32>, rows: usize) -> anyhow::Result<Array2<f32>> {
    anyhow::ensure!(rows > 0 && tokens.len() % rows == 0, "{} values cannot form {rows} rows", tokens.len());
    let width = tokens.len() / rows;
    Ok(tokens
        .as_standard_layout()
        .into_owned()
        .into_shape_with_order((rows, width))?)
}
```

## 3. Prerequisites outside the layers

These are changes to production code, outside the layer files:

1. **A text value.** Add `DataStorage::Text(String)` in `core/src/data.rs` so data sheets can
   hold training text, with whatever `DataType`/loader support the sheets need to produce it.
2. **Training rows.** Cut the corpus into windows of `seq + 1` bytes, one row per window, with
   a stride of `seq / 2` for example. `TextInput` reads bytes `0..seq` and `NextTokenOutput` reads
   bytes `1..seq + 1`, so each row teaches `seq` predictions.
3. **The tokenizer.** The tokenizer is byte-level: each UTF-8 byte is one token, so vocab = 256
   and nothing is ever out of vocabulary. Padding uses byte `0` as an input, and padded
   positions get no target.

```rust
/// Turns text into byte tokens and back.
pub struct ByteTokenizer;

impl ByteTokenizer {
    pub const VOCAB: usize = 256;

    pub fn encode(text: &str) -> Vec<usize> {
        text.bytes()
            .map(usize::from)
            .collect()
    }

    /// Decodes tokens, replacing any invalid UTF-8 with `�`.
    pub fn decode(tokens: &[usize]) -> String {
        let bytes = tokens
            .iter()
            .map(|&token| token as u8)
            .collect::<Vec<_>>();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
```

## 4. Layer implementations

Every layer follows the house pattern: `#[typetag::serde]`, an `inventory::submit!` entry, and
gradients summed in `back_propagate` then stepped in `perform_epoch_step`. The code assumes these
imports, trimmed per file:

```rust
use ndarray::{Array1, Array2, ArrayView2, Axis, s};
use ndarray_rand::{RandomExt, rand_distr::Uniform};
use serde::{Deserialize, Serialize};

use crate::{
    data::{DataSheet, DataStorage},
    layers::{Layer, LayerType, sequence::{to_sequences, to_tokens, token_width}, weights::Weights},
    model::ColumnScore
};
```

| Layer | Learns | Input → output columns |
|---|---|---|
| [`TextInput`](#41-textinput) | – | text → `seq` |
| [`TokenEmbedding`](#42-tokenembedding) | `vocab × d` table | `seq` → `seq·d` |
| [`PositionEmbedding`](#43-positionembedding) | `seq·d` vector | `seq·d` → `seq·d` |
| [`TokenWeights`](#44-tokenweights) | `d_in × d_out` + bias | `seq·d_in` → `seq·d_out` |
| [`LayerNorm`](#45-layernorm) | scale, shift (`d` each) | `seq·d` → `seq·d` |
| [`Gelu`](#46-gelu) | – | `n` → `n` |
| [`CausalAttention`](#47-causalattention) | – | `seq·3d` → `seq·d` |
| [`Add`](#48-add) | – | `parts·n` → `n` |
| [`NextTokenOutput`](#49-nexttokenoutput) | – | `seq·vocab` → `seq·vocab` |

### 4.1 `TextInput`

The model's input node. It reads a text column and gives `seq` byte ids per row.

```rust
/// Reads a text column as `seq_len` byte tokens, padded with 0.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TextInput {
    column: usize,
    seq_len: usize
}

impl TextInput {
    pub fn new(column: usize, seq_len: usize) -> Self { Self { column, seq_len } }
}

inventory::submit! {
    LayerType { name: "TextInput", create: || Box::new(TextInput::new(0, 64)) }
}

#[typetag::serde]
impl Layer for TextInput {
    fn output_size(&self, _previous_layer_num_outputs: usize) -> usize { self.seq_len }

    fn prepare_train(&mut self, _sample_data: &DataSheet, _previous: usize) -> anyhow::Result<()> {
        Ok(())
    }

    /// The ids are already encoded, so they pass through.
    fn transform(&self, inputs: ArrayView2<f32>) -> anyhow::Result<Array2<f32>> {
        Ok(inputs.to_owned())
    }

    fn back_propagate(
        &mut self,
        _inputs: ArrayView2<f32>,
        _outputs: ArrayView2<f32>,
        output_gradient: ArrayView2<f32>
    ) -> anyhow::Result<Array2<f32>> {
        Ok(output_gradient.to_owned())
    }

    fn encode_inputs(&self, rows: &[&[DataStorage]]) -> anyhow::Result<Array2<f32>> {
        let mut ids = Array2::zeros((rows.len(), self.seq_len));
        for (row, mut encoded) in rows.iter().zip(ids.rows_mut()) {
            let text = text_column(row, self.column)?;
            for (id, byte) in encoded.iter_mut().zip(text.bytes()) {
                *id = f32::from(byte);
            }
        }
        Ok(ids)
    }
}

/// The text in `column` of a data sheet row.
fn text_column<'a>(row: &'a [DataStorage], column: usize) -> anyhow::Result<&'a str> {
    match row.get(column) {
        Some(DataStorage::Text(text)) => Ok(text),
        other => anyhow::bail!("column {column} should hold text but holds {other:?}")
    }
}
```

### 4.2 `TokenEmbedding`

Turns each id into a learned vector. Looking up row `id` is exactly a one-hot vector times a
bias-free `Weights` matrix, without multiplying all the zeros.

```text
forward:   y[t] = E[id_t]
backward:  ∂L/∂E[id_t] += ∂L/∂y[t]       (ids get no gradient)
```

```rust
/// A learned `vocab × width` table that replaces each token id with its row.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TokenEmbedding {
    vocab: usize,
    width: usize,
    table: Option<Array2<f32>>,
    #[serde(skip, default)]
    gradient: Option<Array2<f32>>
}

impl TokenEmbedding {
    pub fn new(vocab: usize, width: usize) -> Self {
        Self { vocab, width, table: None, gradient: None }
    }
}

inventory::submit! {
    LayerType { name: "TokenEmbedding", create: || Box::new(TokenEmbedding::new(256, 128)) }
}

#[typetag::serde]
impl Layer for TokenEmbedding {
    /// One `width` vector for each id.
    fn output_size(&self, previous_layer_num_outputs: usize) -> usize {
        previous_layer_num_outputs * self.width
    }

    fn prepare_train(&mut self, _sample_data: &DataSheet, _previous: usize) -> anyhow::Result<()> {
        self.table = Some(Array2::random((self.vocab, self.width), Uniform::new(-0.02, 0.02)));
        self.gradient = None;
        Ok(())
    }

    fn transform(&self, inputs: ArrayView2<f32>) -> anyhow::Result<Array2<f32>> {
        let Some(table) = &self.table else { anyhow::bail!("TokenEmbedding layer not prepared") };
        let width = self.width;

        let mut outputs = Array2::zeros((inputs.nrows(), inputs.ncols() * width));
        for ((row, position), &id) in inputs.indexed_iter() {
            let id = token_id(id, self.vocab)?;
            outputs
                .slice_mut(s![row, position * width .. (position + 1) * width])
                .assign(&table.row(id));
        }
        Ok(outputs)
    }

    fn back_propagate(
        &mut self,
        inputs: ArrayView2<f32>,
        _outputs: ArrayView2<f32>,
        output_gradient: ArrayView2<f32>
    ) -> anyhow::Result<Array2<f32>> {
        anyhow::ensure!(self.table.is_some(), "TokenEmbedding layer not prepared");
        let width = self.width;
        anyhow::ensure!(
            output_gradient.dim() == (inputs.nrows(), inputs.ncols() * width),
            "TokenEmbedding got {:?} ids but {:?} gradients", inputs.dim(), output_gradient.dim()
        );

        // every use of a token adds its position's gradient to that token's row
        let gradient = self.gradient.get_or_insert_with(|| Array2::zeros((self.vocab, width)));
        for ((row, position), &id) in inputs.indexed_iter() {
            let id = token_id(id, self.vocab)?;
            let mut token_gradient = gradient.row_mut(id);
            token_gradient += &output_gradient.slice(s![row, position * width .. (position + 1) * width]);
        }

        // ids are not differentiable
        Ok(Array2::zeros(inputs.raw_dim()))
    }

    fn perform_epoch_step(&mut self, learning_rate: f32, n: f32) -> anyhow::Result<()> {
        let (Some(table), Some(gradient)) = (&mut self.table, &mut self.gradient) else {
            anyhow::bail!("TokenEmbedding stepped before back propagation")
        };
        table.zip_mut_with(gradient, |weight, gradient| *weight -= learning_rate * gradient / n);
        gradient.fill(0.0);
        Ok(())
    }
}

/// Checks that an encoded id is a whole number inside the vocabulary.
fn token_id(value: f32, vocab: usize) -> anyhow::Result<usize> {
    anyhow::ensure!(
        value >= 0.0 && value.fract() == 0.0 && (value as usize) < vocab,
        "token id {value} is outside the vocabulary of {vocab}"
    );
    Ok(value as usize)
}
```

### 4.3 `PositionEmbedding`

Attention can't tell positions apart on its own, so each `(position, feature)` column gets a
learned offset. Because a row is a flattened sequence, this is just one bias per column.

```text
forward:   y = x + P
backward:  ∂L/∂P = Σ_rows ∂L/∂y      ∂L/∂x = ∂L/∂y
```

```rust
/// Adds a learned value to every column, which gives each position its own learned vector.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PositionEmbedding {
    table: Option<Array1<f32>>,
    #[serde(skip, default)]
    gradient: Option<Array1<f32>>
}

inventory::submit! {
    LayerType { name: "PositionEmbedding", create: || Box::new(PositionEmbedding::default()) }
}

#[typetag::serde]
impl Layer for PositionEmbedding {
    fn output_size(&self, previous_layer_num_outputs: usize) -> usize { previous_layer_num_outputs }

    fn prepare_train(&mut self, _sample_data: &DataSheet, previous: usize) -> anyhow::Result<()> {
        self.table = Some(Array1::random(previous, Uniform::new(-0.02, 0.02)));
        self.gradient = None;
        Ok(())
    }

    fn transform(&self, inputs: ArrayView2<f32>) -> anyhow::Result<Array2<f32>> {
        let Some(table) = &self.table else { anyhow::bail!("PositionEmbedding layer not prepared") };
        anyhow::ensure!(inputs.ncols() == table.len(), "PositionEmbedding expected {} columns but got {}", table.len(), inputs.ncols());
        Ok(&inputs + table)
    }

    fn back_propagate(
        &mut self,
        _inputs: ArrayView2<f32>,
        _outputs: ArrayView2<f32>,
        output_gradient: ArrayView2<f32>
    ) -> anyhow::Result<Array2<f32>> {
        let gradient = self.gradient.get_or_insert_with(|| Array1::zeros(output_gradient.ncols()));
        *gradient += &output_gradient.sum_axis(Axis(0));
        Ok(output_gradient.to_owned())
    }

    fn perform_epoch_step(&mut self, learning_rate: f32, n: f32) -> anyhow::Result<()> {
        let (Some(table), Some(gradient)) = (&mut self.table, &mut self.gradient) else {
            anyhow::bail!("PositionEmbedding stepped before back propagation")
        };
        table.zip_mut_with(gradient, |weight, gradient| *weight -= learning_rate * gradient / n);
        gradient.fill(0.0);
        Ok(())
    }
}
```

### 4.4 `TokenWeights`

`Weights` applied separately to each token, with the same matrix shared across every position.
It wraps the existing layer, so the math, initialization and weight decay are all reused.

```rust
/// A dense layer applied to each of `seq_len` tokens on its own, sharing one matrix.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TokenWeights {
    seq_len: usize,
    weights: Weights
}

impl TokenWeights {
    pub fn new(seq_len: usize, num_outputs: usize, weight_decay: f32) -> Self {
        Self { seq_len, weights: Weights::random(num_outputs, weight_decay) }
    }
}

inventory::submit! {
    LayerType { name: "TokenWeights", create: || Box::new(TokenWeights::new(64, 128, 0.0)) }
}

#[typetag::serde]
impl Layer for TokenWeights {
    fn output_size(&self, _previous_layer_num_outputs: usize) -> usize {
        self.seq_len * self.weights.depth()
    }

    fn prepare_train(&mut self, sample_data: &DataSheet, previous: usize) -> anyhow::Result<()> {
        let width = token_width(previous, self.seq_len)?;
        self.weights.prepare_train(sample_data, width)
    }

    fn transform(&self, inputs: ArrayView2<f32>) -> anyhow::Result<Array2<f32>> {
        let tokens = to_tokens(inputs, token_width(inputs.ncols(), self.seq_len)?)?;
        to_sequences(self.weights.transform(tokens.view())?, inputs.nrows())
    }

    fn back_propagate(
        &mut self,
        inputs: ArrayView2<f32>,
        outputs: ArrayView2<f32>,
        output_gradient: ArrayView2<f32>
    ) -> anyhow::Result<Array2<f32>> {
        let depth = self.weights.depth();
        let input_tokens = to_tokens(inputs, token_width(inputs.ncols(), self.seq_len)?)?;
        let output_tokens = to_tokens(outputs, depth)?;
        let gradient_tokens = to_tokens(output_gradient, depth)?;

        let input_gradient = self.weights.back_propagate(
            input_tokens.view(),
            output_tokens.view(),
            gradient_tokens.view()
        )?;
        to_sequences(input_gradient, inputs.nrows())
    }

    fn perform_epoch_step(&mut self, learning_rate: f32, n: f32) -> anyhow::Result<()> {
        self.weights.perform_epoch_step(learning_rate, n)
    }
}
```

> `Weights`' He initialization (`±sqrt(2 / width)`) works for a 4-block model. GPT-2/3 use
> normal(0, 0.02), and scale the output projections by `1/sqrt(2L)`, which matters more
> as models get deeper.

### 4.5 `LayerNorm`

Rescales each token to mean 0 and variance 1, then applies a learned scale (γ) and shift (β).
This keeps activations at a stable size through deep stacks.

```text
forward:   x̂ = (x − μ) / σ           σ = sqrt(var + ε)
           y = γ ⊙ x̂ + β
backward:  ∂L/∂γ = Σ dy ⊙ x̂          ∂L/∂β = Σ dy
           dx̂ = dy ⊙ γ
           dx = (1/σ) · (dx̂ − mean(dx̂) − x̂ · mean(dx̂ ⊙ x̂))
```

```rust
/// Normalizes each of `seq_len` tokens, then applies a learned scale and shift.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerNorm {
    seq_len: usize,
    epsilon: f32,
    params: Option<LayerNormParams>,
    #[serde(skip, default)]
    gradient: Option<LayerNormParams>
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerNormParams {
    scale: Array1<f32>,
    shift: Array1<f32>
}

impl LayerNorm {
    pub fn new(seq_len: usize) -> Self {
        Self { seq_len, epsilon: 1e-5, params: None, gradient: None }
    }
}

inventory::submit! {
    LayerType { name: "LayerNorm", create: || Box::new(LayerNorm::new(64)) }
}

#[typetag::serde]
impl Layer for LayerNorm {
    fn output_size(&self, previous_layer_num_outputs: usize) -> usize { previous_layer_num_outputs }

    fn prepare_train(&mut self, _sample_data: &DataSheet, previous: usize) -> anyhow::Result<()> {
        let width = token_width(previous, self.seq_len)?;
        self.params = Some(LayerNormParams { scale: Array1::ones(width), shift: Array1::zeros(width) });
        self.gradient = None;
        Ok(())
    }

    fn transform(&self, inputs: ArrayView2<f32>) -> anyhow::Result<Array2<f32>> {
        let Some(params) = &self.params else { anyhow::bail!("LayerNorm layer not prepared") };
        let tokens = to_tokens(inputs, params.scale.len())?;
        let (normalized, _) = normalize(&tokens, self.epsilon);
        to_sequences(normalized * &params.scale + &params.shift, inputs.nrows())
    }

    fn back_propagate(
        &mut self,
        inputs: ArrayView2<f32>,
        _outputs: ArrayView2<f32>,
        output_gradient: ArrayView2<f32>
    ) -> anyhow::Result<Array2<f32>> {
        let Some(params) = &self.params else { anyhow::bail!("LayerNorm layer not prepared") };
        let width = params.scale.len();
        let tokens = to_tokens(inputs, width)?;
        let gradient_tokens = to_tokens(output_gradient, width)?;
        let (normalized, inverse_deviation) = normalize(&tokens, self.epsilon);

        // learned scale and shift
        let gradient = self.gradient.get_or_insert_with(|| LayerNormParams {
            scale: Array1::zeros(width),
            shift: Array1::zeros(width)
        });
        gradient.scale += &(&gradient_tokens * &normalized).sum_axis(Axis(0));
        gradient.shift += &gradient_tokens.sum_axis(Axis(0));

        // back through the normalization, per token
        let normalized_gradient = &gradient_tokens * &params.scale;
        let mean_gradient = (normalized_gradient.sum_axis(Axis(1)) / width as f32).insert_axis(Axis(1));
        let mean_projection = ((&normalized_gradient * &normalized).sum_axis(Axis(1)) / width as f32)
            .insert_axis(Axis(1));
        let input_gradient = (&normalized_gradient - &mean_gradient - &normalized * &mean_projection)
            * &inverse_deviation.insert_axis(Axis(1));

        to_sequences(input_gradient, inputs.nrows())
    }

    fn perform_epoch_step(&mut self, learning_rate: f32, n: f32) -> anyhow::Result<()> {
        let (Some(params), Some(gradient)) = (&mut self.params, &mut self.gradient) else {
            anyhow::bail!("LayerNorm stepped before back propagation")
        };
        params.scale.zip_mut_with(&gradient.scale, |value, gradient| *value -= learning_rate * gradient / n);
        params.shift.zip_mut_with(&gradient.shift, |value, gradient| *value -= learning_rate * gradient / n);
        gradient.scale.fill(0.0);
        gradient.shift.fill(0.0);
        Ok(())
    }
}

/// Each token normalized to mean 0 and variance 1, and 1/σ for each token.
fn normalize(tokens: &Array2<f32>, epsilon: f32) -> (Array2<f32>, Array1<f32>) {
    let width = tokens.ncols() as f32;
    let mean = (tokens.sum_axis(Axis(1)) / width).insert_axis(Axis(1));
    let centered = tokens - &mean;
    let variance = centered.mapv(|value| value * value).sum_axis(Axis(1)) / width;
    let inverse_deviation = variance.mapv(|variance| 1.0 / (variance + epsilon).sqrt());
    let normalized = &centered * &inverse_deviation.view().insert_axis(Axis(1));
    (normalized, inverse_deviation)
}
```

### 4.6 `Gelu`

A smooth version of `ZeroNegative`. `ZeroNegative` also works fine at this size, so `Gelu` is
optional.

```text
forward:   y = ½ x (1 + tanh(k (x + 0.044715 x³)))        k = sqrt(2/π)
backward:  dy/dx = ½ (1 + t) + ½ x (1 − t²) · k (1 + 3·0.044715 x²)     t = tanh(…)
```

```rust
/// GELU activation, the tanh approximation GPT uses.
#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
pub struct Gelu;

inventory::submit! {
    LayerType { name: "Gelu", create: || Box::new(Gelu) }
}

const GELU_K: f32 = 0.797_884_6; // sqrt(2 / π)
const GELU_C: f32 = 0.044_715;

#[typetag::serde]
impl Layer for Gelu {
    fn output_size(&self, previous_layer_num_outputs: usize) -> usize { previous_layer_num_outputs }

    fn prepare_train(&mut self, _sample_data: &DataSheet, _previous: usize) -> anyhow::Result<()> {
        Ok(())
    }

    fn transform(&self, inputs: ArrayView2<f32>) -> anyhow::Result<Array2<f32>> {
        Ok(inputs.mapv(|x| 0.5 * x * (1.0 + (GELU_K * (x + GELU_C * x * x * x)).tanh())))
    }

    fn back_propagate(
        &mut self,
        inputs: ArrayView2<f32>,
        _outputs: ArrayView2<f32>,
        output_gradient: ArrayView2<f32>
    ) -> anyhow::Result<Array2<f32>> {
        anyhow::ensure!(inputs.dim() == output_gradient.dim(), "Gelu got {:?} inputs but {:?} gradients", inputs.dim(), output_gradient.dim());
        let slope = inputs.mapv(|x| {
            let t = (GELU_K * (x + GELU_C * x * x * x)).tanh();
            0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_K * (1.0 + 3.0 * GELU_C * x * x)
        });
        Ok(slope * &output_gradient)
    }
}
```

### 4.7 `CausalAttention`

This is the core of the transformer. It has **no parameters**: the Q/K/V projection is the
`TokenWeights → 3d` before it, and the output projection is the `TokenWeights → d` after it.
Its input is each token's `[Q | K | V]` side by side. Each head works on its own slice of
`d / heads` columns.

```text
for each head:
    S = Q Kᵀ / sqrt(d_head)                 (seq × seq)
    S[i][j] = −∞ for j > i                  causal mask: no looking ahead
    A = softmax over each row of S
    Y = A V

backward, given dY:
    dV = Aᵀ dY
    dA = dY Vᵀ
    dS = A ⊙ (dA − rowsum(dA ⊙ A))           softmax backward; masked entries stay 0
    dQ = dS K / sqrt(d_head)
    dK = dSᵀ Q / sqrt(d_head)
```

The attention matrix `A` is recomputed in the backward pass from `inputs` rather than cached,
which keeps the layer stateless.

```rust
/// Multi-head causal self-attention over `seq_len` tokens of `[Q | K | V]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CausalAttention {
    seq_len: usize,
    heads: usize
}

impl CausalAttention {
    pub fn new(seq_len: usize, heads: usize) -> Self { Self { seq_len, heads } }

    /// The model width `d` and the width of each head, from a row of `seq_len · 3d` values.
    fn widths(&self, row_width: usize) -> anyhow::Result<(usize, usize)> {
        let qkv_width = token_width(row_width, self.seq_len)?;
        anyhow::ensure!(qkv_width % 3 == 0, "CausalAttention needs Q, K and V for each token, but tokens are {qkv_width} wide");
        let width = qkv_width / 3;
        anyhow::ensure!(
            self.heads > 0 && width % self.heads == 0,
            "a width of {width} cannot be split into {} heads", self.heads
        );
        Ok((width, width / self.heads))
    }
}

inventory::submit! {
    LayerType { name: "CausalAttention", create: || Box::new(CausalAttention::new(64, 4)) }
}

#[typetag::serde]
impl Layer for CausalAttention {
    fn output_size(&self, previous_layer_num_outputs: usize) -> usize { previous_layer_num_outputs / 3 }

    fn prepare_train(&mut self, _sample_data: &DataSheet, previous: usize) -> anyhow::Result<()> {
        self.widths(previous).map(|_| ())
    }

    fn transform(&self, inputs: ArrayView2<f32>) -> anyhow::Result<Array2<f32>> {
        let (width, head_width) = self.widths(inputs.ncols())?;
        let scale = 1.0 / (head_width as f32).sqrt();

        let mut outputs = Array2::zeros((inputs.nrows(), self.seq_len * width));
        for (row, mut output) in inputs.rows().into_iter().zip(outputs.rows_mut()) {
            let qkv = row.to_owned().into_shape_with_order((self.seq_len, 3 * width))?;
            let mut attended = Array2::zeros((self.seq_len, width));
            for head in 0..self.heads {
                let [query, key, value] = head_parts(&qkv, width, head, head_width);
                let attention = causal_softmax(query.dot(&key.t()) * scale);
                attended
                    .slice_mut(s![.., head * head_width .. (head + 1) * head_width])
                    .assign(&attention.dot(&value));
            }
            output.assign(&attended.into_shape_with_order(self.seq_len * width)?);
        }
        Ok(outputs)
    }

    fn back_propagate(
        &mut self,
        inputs: ArrayView2<f32>,
        _outputs: ArrayView2<f32>,
        output_gradient: ArrayView2<f32>
    ) -> anyhow::Result<Array2<f32>> {
        let (width, head_width) = self.widths(inputs.ncols())?;
        anyhow::ensure!(
            output_gradient.dim() == (inputs.nrows(), self.seq_len * width),
            "CausalAttention got {:?} inputs but {:?} gradients", inputs.dim(), output_gradient.dim()
        );
        let scale = 1.0 / (head_width as f32).sqrt();

        let mut input_gradient = Array2::zeros(inputs.raw_dim());
        let rows = inputs.rows().into_iter()
            .zip(output_gradient.rows())
            .zip(input_gradient.rows_mut());
        for ((row, gradient_row), mut input_gradient_row) in rows {
            let qkv = row.to_owned().into_shape_with_order((self.seq_len, 3 * width))?;
            let gradient = gradient_row.to_owned().into_shape_with_order((self.seq_len, width))?;
            let mut qkv_gradient = Array2::<f32>::zeros((self.seq_len, 3 * width));

            for head in 0..self.heads {
                let [query, key, value] = head_parts(&qkv, width, head, head_width);
                let attention = causal_softmax(query.dot(&key.t()) * scale);
                let head_gradient = gradient.slice(s![.., head * head_width .. (head + 1) * head_width]);

                let value_gradient = attention.t().dot(&head_gradient);
                let attention_gradient = head_gradient.dot(&value.t());
                let row_sums = (&attention_gradient * &attention)
                    .sum_axis(Axis(1))
                    .insert_axis(Axis(1));
                let score_gradient = &attention * &(&attention_gradient - &row_sums);
                let query_gradient = score_gradient.dot(&key) * scale;
                let key_gradient = score_gradient.t().dot(&query) * scale;

                for (part, part_gradient) in [query_gradient, key_gradient, value_gradient].iter().enumerate() {
                    let start = part * width + head * head_width;
                    qkv_gradient
                        .slice_mut(s![.., start .. start + head_width])
                        .assign(part_gradient);
                }
            }
            input_gradient_row.assign(&qkv_gradient.into_shape_with_order(self.seq_len * 3 * width)?);
        }
        Ok(input_gradient)
    }
}

/// One head's query, key and value columns from a `seq × 3d` matrix.
fn head_parts(qkv: &Array2<f32>, width: usize, head: usize, head_width: usize) -> [ArrayView2<'_, f32>; 3] {
    [0, 1, 2].map(|part| {
        let start = part * width + head * head_width;
        qkv.slice(s![.., start .. start + head_width])
    })
}

/// Softmax over each row, where row `i` only sees columns `0..=i`.  Later columns are 0.
fn causal_softmax(mut scores: Array2<f32>) -> Array2<f32> {
    for (i, mut row) in scores.rows_mut().into_iter().enumerate() {
        let mut visible = row.slice_mut(s![..= i]);
        let max = visible.fold(f32::NEG_INFINITY, |max, &score| max.max(score));
        visible.mapv_inplace(|score| (score - max).exp());
        let sum = visible.sum();
        visible.mapv_inplace(|exp| exp / sum);
        row.slice_mut(s![i + 1 ..]).fill(0.0);
    }
    scores
}
```

> Cost: `O(seq² · d)` per sequence for each block. Keep `seq` at 128 or below on a CPU.

### 4.8 `Add`

The residual join. A node with two inputs receives them side by side, so `Add` splits the row
into `parts` equal chunks and sums them. Backward copies the gradient to every chunk, and the
model routes each copy back to its own input.

```rust
/// Sums `parts` equally sized inputs, used for residual connections.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Add {
    parts: usize
}

impl Add {
    pub fn new(parts: usize) -> Self { Self { parts } }
}

inventory::submit! {
    LayerType { name: "Add", create: || Box::new(Add::new(2)) }
}

#[typetag::serde]
impl Layer for Add {
    fn output_size(&self, previous_layer_num_outputs: usize) -> usize {
        previous_layer_num_outputs / self.parts.max(1)
    }

    fn prepare_train(&mut self, _sample_data: &DataSheet, previous: usize) -> anyhow::Result<()> {
        token_width(previous, self.parts).map(|_| ())
    }

    fn transform(&self, inputs: ArrayView2<f32>) -> anyhow::Result<Array2<f32>> {
        let width = token_width(inputs.ncols(), self.parts)?;
        Ok((0..self.parts).fold(Array2::zeros((inputs.nrows(), width)), |sum, part| {
            sum + &inputs.slice(s![.., part * width .. (part + 1) * width])
        }))
    }

    fn back_propagate(
        &mut self,
        _inputs: ArrayView2<f32>,
        _outputs: ArrayView2<f32>,
        output_gradient: ArrayView2<f32>
    ) -> anyhow::Result<Array2<f32>> {
        Ok(ndarray::concatenate(Axis(1), &vec![output_gradient; self.parts])?)
    }
}
```

### 4.9 `NextTokenOutput`

The model's output node. It applies a softmax over the vocabulary at every position, and its
target is the same text moved one byte left. Like `OutputSchema`, `output_loss` returns
`p − target`, so `back_propagate` passes the gradient straight through. Padded positions have
an all-zero target, which masks them out of both the loss and the gradient.

```rust
/// Next-token probabilities for each of `seq_len` positions, scored against the text shifted
/// one byte left.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NextTokenOutput {
    column: usize,
    seq_len: usize,
    vocab: usize
}

impl NextTokenOutput {
    pub fn new(column: usize, seq_len: usize, vocab: usize) -> Self { Self { column, seq_len, vocab } }
}

inventory::submit! {
    LayerType { name: "NextTokenOutput", create: || Box::new(NextTokenOutput::new(0, 64, 256)) }
}

#[typetag::serde]
impl Layer for NextTokenOutput {
    fn output_size(&self, _previous_layer_num_outputs: usize) -> usize { self.seq_len * self.vocab }

    fn prepare_train(&mut self, _sample_data: &DataSheet, previous: usize) -> anyhow::Result<()> {
        anyhow::ensure!(
            previous == self.seq_len * self.vocab,
            "NextTokenOutput needs {} scores per row but the layer before gives {previous}", self.seq_len * self.vocab
        );
        Ok(())
    }

    /// Softmax over the vocabulary at every position.
    fn transform(&self, scores: ArrayView2<f32>) -> anyhow::Result<Array2<f32>> {
        let mut tokens = to_tokens(scores, self.vocab)?;
        for mut row in tokens.rows_mut() {
            let max = row.fold(f32::NEG_INFINITY, |max, &score| max.max(score));
            row.mapv_inplace(|score| (score - max).exp());
            let sum = row.sum();
            row.mapv_inplace(|exp| exp / sum);
        }
        to_sequences(tokens, scores.nrows())
    }

    /// `output_loss` already gives the gradient with respect to the scores.
    fn back_propagate(
        &mut self,
        _inputs: ArrayView2<f32>,
        _outputs: ArrayView2<f32>,
        output_gradient: ArrayView2<f32>
    ) -> anyhow::Result<Array2<f32>> {
        Ok(output_gradient.to_owned())
    }

    /// One-hot of the byte after each position.  Positions past the end of the text stay all 0.
    fn encode_targets(&self, rows: &[&[DataStorage]]) -> anyhow::Result<Array2<f32>> {
        let mut targets = Array2::zeros((rows.len(), self.seq_len * self.vocab));
        for (row, mut encoded) in rows.iter().zip(targets.rows_mut()) {
            let text = text_column(row, self.column)?;
            for (position, byte) in text.bytes().skip(1).take(self.seq_len).enumerate() {
                encoded[position * self.vocab + usize::from(byte)] = 1.0;
            }
        }
        Ok(targets)
    }

    /// Cross-entropy summed over every position with a target.
    fn output_loss(
        &self,
        outputs: ArrayView2<f32>,
        targets: ArrayView2<f32>
    ) -> anyhow::Result<(f32, Array2<f32>)> {
        anyhow::ensure!(outputs.dim() == targets.dim(), "NextTokenOutput got {:?} outputs but {:?} targets", outputs.dim(), targets.dim());
        let loss = -(&targets * &outputs.mapv(|p| (p + 1e-7).ln())).sum();

        // padded positions have no target, so they give no gradient
        let probabilities = to_tokens(outputs, self.vocab)?;
        let expected = to_tokens(targets, self.vocab)?;
        let has_target = expected.sum_axis(Axis(1)).insert_axis(Axis(1));
        let gradient = (&probabilities - &expected) * &has_target;

        Ok((loss, to_sequences(gradient, outputs.nrows())?))
    }

    /// The share of positions where the most likely byte is the right one.
    fn evaluate(
        &self,
        outputs: ArrayView2<f32>,
        targets: ArrayView2<f32>
    ) -> anyhow::Result<Vec<ColumnScore>> {
        let probabilities = to_tokens(outputs, self.vocab)?;
        let expected = to_tokens(targets, self.vocab)?;

        let (mut correct, mut total) = (0, 0);
        for (predicted, target) in probabilities.rows().into_iter().zip(expected.rows()) {
            let Some(target) = best_token(target.iter().copied()).filter(|_| target.sum() > 0.0) else { continue };
            total += 1;
            if best_token(predicted.iter().copied()) == Some(target) { correct += 1; }
        }
        Ok(vec![ColumnScore::Accuracy {
            column: "next token".into(),
            accuracy: correct as f32 / total.max(1) as f32
        }])
    }

    /// The most likely next byte at every position, as text.
    fn decode_outputs(&self, outputs: ArrayView2<f32>) -> anyhow::Result<Vec<Vec<(usize, DataStorage)>>> {
        let probabilities = to_tokens(outputs, self.vocab)?;
        probabilities
            .rows()
            .into_iter()
            .map(|row| best_token(row.iter().copied()).unwrap_or(0))
            .collect::<Vec<_>>()
            .chunks(self.seq_len)
            .map(|tokens| Ok(vec![(self.column, DataStorage::Text(ByteTokenizer::decode(tokens)))]))
            .collect()
    }
}

/// Index of the highest value.
fn best_token(values: impl Iterator<Item = f32>) -> Option<usize> {
    values
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(index, _)| index)
}
```

## 5. Wiring the model

Built with the existing `ModelDesigner::add_node`. Each `x` that feeds both a sub-layer and an
`Add` is a node with two readers, and the model sums the gradients coming back from both.

```rust
const SEQ: usize = 64;
const VOCAB: usize = ByteTokenizer::VOCAB;
const WIDTH: usize = 128;
const HEADS: usize = 4;
const BLOCKS: usize = 4;
const DECAY: f32 = 0.01;

fn gpt_designer(text_column: usize) -> ModelDesigner {
    let mut design = ModelDesigner::new();

    let input = design.add_node(TextInput::new(text_column, SEQ), vec![]);
    let embedded = design.add_node(TokenEmbedding::new(VOCAB, WIDTH), vec![input]);
    let mut x = design.add_node(PositionEmbedding::default(), vec![embedded]);

    for _ in 0..BLOCKS {
        // attention: x + Proj(Attn(QKV(LN(x))))
        let norm = design.add_node(LayerNorm::new(SEQ), vec![x]);
        let qkv = design.add_node(TokenWeights::new(SEQ, 3 * WIDTH, DECAY), vec![norm]);
        let attended = design.add_node(CausalAttention::new(SEQ, HEADS), vec![qkv]);
        let projected = design.add_node(TokenWeights::new(SEQ, WIDTH, DECAY), vec![attended]);
        let h = design.add_node(Add::new(2), vec![x, projected]);

        // MLP: h + Down(Gelu(Up(LN(h))))
        let norm = design.add_node(LayerNorm::new(SEQ), vec![h]);
        let up = design.add_node(TokenWeights::new(SEQ, 4 * WIDTH, DECAY), vec![norm]);
        let activated = design.add_node(Gelu, vec![up]);
        let down = design.add_node(TokenWeights::new(SEQ, WIDTH, DECAY), vec![activated]);
        x = design.add_node(Add::new(2), vec![h, down]);
    }

    let norm = design.add_node(LayerNorm::new(SEQ), vec![x]);
    let scores = design.add_node(TokenWeights::new(SEQ, VOCAB, 0.0), vec![norm]);
    design.add_node(NextTokenOutput::new(text_column, SEQ, VOCAB), vec![scores]);
    design
}
```

Parameter count at these sizes: embeddings 33k + positions 8k + 4 blocks × ~198k + head 33k,
about **0.86M** in total.

## 6. Generating text

Generation runs outside the layers, using `Model::find_probabilities`:

1. Encode the prompt. Keep the last `SEQ` bytes and pad to `SEQ` if it is shorter.
2. Run the model and take the `vocab` probabilities at the **last real position**.
3. Sample one byte: raise each probability to the power `1 / temperature` and sample, or just
   take the highest for greedy decoding.
4. Append the byte and repeat from step 1 until there are enough bytes or a stop byte appears.
5. Decode the bytes with `ByteTokenizer::decode`.

```rust
fn generate(model: &Model, prompt: &str, new_tokens: usize, temperature: f32) -> anyhow::Result<String> {
    let mut tokens = ByteTokenizer::encode(prompt);
    let mut rng = rand::thread_rng();

    for _ in 0..new_tokens {
        let window = &tokens[tokens.len().saturating_sub(SEQ)..];
        let row = [DataStorage::Text(ByteTokenizer::decode(window))];
        let probabilities = model.find_probabilities(&row)?;

        let last = window.len().saturating_sub(1);
        let next = &probabilities[last * VOCAB .. (last + 1) * VOCAB];
        let weights = next.iter().map(|p| p.powf(1.0 / temperature));
        let choice = rand::distributions::WeightedIndex::new(weights)?;
        tokens.push(rand::distributions::Distribution::sample(&choice, &mut rng));
    }
    Ok(ByteTokenizer::decode(&tokens))
}
```

> `ByteTokenizer::decode` followed by `encode` is lossy if a window cuts a multi-byte UTF-8
> character. That's fine for ASCII corpora. Otherwise, add a `DataStorage` path that carries
> raw token ids.

## 7. Testing

The backward math here is easy to get subtly wrong and still have training "kind of" work.
Each layer should get a **finite-difference gradient check**:

1. Build a tiny layer (`seq = 3`, `d = 4`, `heads = 2`) and a random input `x`.
2. Use the loss `L = Σ (transform(x) ⊙ R)` for a fixed random `R`, so `∂L/∂y = R`.
3. Compare `back_propagate(x, y, R)` with `(L(x + ε eᵢ) − L(x − ε eᵢ)) / 2ε` for every `i`,
   with `ε ≈ 1e-3` and a relative tolerance of about `1e-2` (f32).
4. Do the same for parameters (embedding rows, γ/β, `TokenWeights`) by perturbing them and
   checking the summed gradient that `perform_epoch_step` applies.

Extra checks worth adding:

* **Causality:** changing token `j` must not change `CausalAttention`'s output at any position
  `i < j`.
* **Reshape round trip:** `to_sequences(to_tokens(x, d), rows) == x`.
* **Overfit one batch:** a 1-block model should drive the loss on a single 2-row batch close to 0.
  If it can't, a gradient is wrong.

## 8. Later improvements

| Improvement | Why |
|---|---|
| **AdamW optimizer** shared across learnable layers | Plain SGD trains transformers poorly. Adam plus learning-rate warmup is standard. |
| Mean loss over target tokens instead of the sum | Makes the learning rate independent of `seq`. |
| Tie the `TokenEmbedding` table to the vocab head | Saves `vocab × d` parameters, as GPT-2/3 do. |
| Gradient clipping (global norm 1.0) | Stops loss spikes early in training. |
| `Dropout` layer | Regularization once the corpus is small compared to the model. |
| BPE tokenizer | Sequences about 3–4× shorter for the same text, at the cost of a learned vocabulary. |
| Cache K/V during generation | Avoids recomputing the whole window for each new token. |
