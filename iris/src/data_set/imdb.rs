use tutor_core::{data::{DataSheet, DataType, Role, Schema}, graph::design::DesignGraph, hgface::{self, HGDataSet, HGValidationRules}, nodes::{inputs::Input, mean_pool::MeanPool, outputs::Output, text_embedding::TextEmbedding, weights::Weights, zero_neg::ZeroNegative}};

pub const VOCAB_SIZE: usize = 20_000;
pub const MAX_LENGTH: usize = 512;

pub(crate) fn schema() -> Schema {
    let mut schema = Schema::new();
    schema.push("text", Role::Input, DataType::Text { vocab_size: VOCAB_SIZE, max_len: MAX_LENGTH });
    schema.push("label", Role::Output, DataType::Enum);
    schema
}

pub(crate) async fn load_data() -> anyhow::Result<(DataSheet, DataSheet)> {
    let data_set = HGDataSet::new(
        "stanfordnlp".into(),
        "imdb".into(),
        Some(schema()),
        vec!["plain_text/train-00000-of-00001.parquet".into()],
        HGValidationRules::Interval { interval: 5 }
    );
    hgface::load_data_set(data_set).await
}

pub(crate) fn design_model() -> anyhow::Result<DesignGraph> {
    let mut graph = DesignGraph::default();

    let text = graph.add(Input::new("text".to_string(), DataType::Text { vocab_size: VOCAB_SIZE, max_len: MAX_LENGTH }))?;
    let embed = graph.add(TextEmbedding::new(VOCAB_SIZE + 2, 64, 1e-5, (text, Input::output())))?;
    let pool = graph.add(MeanPool::new(
        (embed, TextEmbedding::output()),
        (embed, TextEmbedding::mask())
    ))?;
    let hidden = graph.add(Weights::new(32, 1e-3, (pool, MeanPool::output())))?;
    let relu = graph.add(ZeroNegative::new((hidden, Weights::output())))?;
    let scores = graph.add(Weights::new(2, 1e-3, (relu, ZeroNegative::output())))?;
    let _output = graph.add(Output::new(
        "label".to_string(),
        DataType::Enum,
        (scores, Weights::output())
    ))?;

    Ok(graph)
}
