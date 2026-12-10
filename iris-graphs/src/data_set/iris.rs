use tutor_core::{data::{DataSheet, DataType, Role, Schema}, graph::design::DesignGraph, hgface::{self, HGDataSet, HGValidationRules}, nodes::{combine::Combine, inputs::Input, outputs::Output, weights::Weights}};

pub(crate) fn schema() -> Schema {
    let mut schema = Schema::new();
    schema.push("SepalLengthCm", Role::Input, DataType::Decimal);
    schema.push("SepalWidthCm", Role::Input, DataType::Decimal);
    schema.push("PetalLengthCm", Role::Input, DataType::Decimal);
    schema.push("PetalWidthCm", Role::Input, DataType::Decimal);
    schema.push("Species", Role::Output, DataType::Enum);
    schema
}

pub(crate) async fn load_data() -> anyhow::Result<(DataSheet, DataSheet)> {
    let data_set = HGDataSet::new(
        "scikit-learn".into(),
        "iris".into(),
        Some(schema()),
        vec!["Iris.csv".into()],
        HGValidationRules::Interval { interval: 5 }
    );
    hgface::load_data_set(data_set).await
}

/// Builds an untrained graph with a single weights layer from the measurements to the species
/// scores.
pub(crate) fn design_model() -> anyhow::Result<DesignGraph> {
    let mut graph = DesignGraph::default();
    let mut inputs = Vec::with_capacity(4);

    for column in ["PetalLengthCm", "PetalWidthCm", "SepalLengthCm", "SepalWidthCm"] {
        let input = graph.add(Input::new(column.to_string(), DataType::Decimal))?;
        inputs.push(input);
    }

    let input_ids = inputs.iter()
        .map(|a| (*a, Input::output()))
        .collect::<Vec<_>>();

    let combiner = graph.add(Combine::new(&input_ids))?;
    let weights = graph.add(Weights::new(3, 1e-2, (combiner, Combine::output())))?;
    let _output = graph.add(Output::new("Species".to_string(), DataType::Enum, (weights, Weights::output())))?;

    Ok(graph)
}
