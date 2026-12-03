use tutor_core::{
    data::{DataSheet, DataType, Role, Schema},
    graph::designer::GraphDesigner,
    hgface::{self, HGDataSet, HGValidationRules}
};

use crate::data_set::Chain;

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
pub(crate) fn design_model(num_outputs: usize) -> anyhow::Result<GraphDesigner> {
    Chain::start()?
        .weights("hidden 1", 64, 1e-4)?
        .relu("hidden 1 relu")?
        .weights("hidden 2", 64, 1e-4)?
        .relu("hidden 2 relu")?
        .weights("scores", num_outputs, 1e-4)?
        .finish()
}
