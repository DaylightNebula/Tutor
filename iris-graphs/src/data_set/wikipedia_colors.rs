use tutor_core::{
    data::{DataSheet, DataType, Role, Schema},
    graph::design::DesignGraph,
    hgface::{self, HGDataSet, HGValidationRules},
    nodes::{
        inputs::Input, outputs::Output, splitter::Splitter, weights::Weights, zero_neg::ZeroNegative
    }
};

/// The columns of the wikipedia colors data sheet: every color's `hex` code as an input, and
/// its hue, saturation, and lightness as integer outputs.
pub(crate) fn schema() -> Schema {
    let mut schema = Schema::new();
    schema.push("hex", Role::Input, DataType::ColorHex);
    schema.push("hue", Role::Output, DataType::Integer);
    schema.push("saturation_hsl", Role::Output, DataType::Integer);
    schema.push("lightness_hsl", Role::Output, DataType::Integer);
    schema
}

/// Pulls the wikipedia colors data set from hugging face, with every 5th row kept for validation.
pub(crate) async fn load_data() -> anyhow::Result<(DataSheet, DataSheet)> {
    let data_set = HGDataSet::new(
        "christopher".into(),
        "wikipedia-colors".into(),
        Some(schema()),
        vec!["data/train-00000-of-00001.parquet".into()],
        HGValidationRules::Interval { interval: 2 }
    );
    hgface::load_data_set(data_set).await
}

/// Builds an untrained graph with two 64 wide ReLU hidden layers from the encoded color to the
/// hue, saturation, and lightness.
pub(crate) fn design_model() -> anyhow::Result<DesignGraph> {
    let mut graph = DesignGraph::default();
    let input = graph.add(Input::new("hex".to_string(), DataType::ColorHex))?;

    // two hidden layers, then one score per output
    let hidden = graph.add(Weights::new(64, 1e-4, (input, Input::output())))?;
    let relu = graph.add(ZeroNegative::new((hidden, Weights::output())))?;
    let hidden = graph.add(Weights::new(64, 1e-4, (relu, ZeroNegative::output())))?;
    let relu = graph.add(ZeroNegative::new((hidden, Weights::output())))?;
    let scores = graph.add(Weights::new(3, 1e-4, (relu, ZeroNegative::output())))?;

    // split the scores between the outputs, in column index order
    let outputs = vec![
        ("hue".to_string(), DataType::Integer),
        ("lightness_hsl".to_string(), DataType::Integer),
        ("saturation_hsl".to_string(), DataType::Integer)
    ];
    let splitter = graph.add(Splitter::new(outputs.clone(), (scores, Weights::output())))?;
    for (index, (column, data_type)) in outputs.into_iter().enumerate() {
        graph.add(Output::new(column, data_type, (splitter, Splitter::output(index))))?;
    }

    Ok(graph)
}
