use tutor_core::{
    data::{DataSheet, DataType, Role, Schema}, designer::ModelDesigner, hgface::{self, HGDataSet, HGValidationRules}, layers::{input_schema::InputSchema, output_schema::OutputSchema, weights::Weights, zero_neg::ZeroNegative}, model::Model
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

/// A single weights layer from the encoded color to the hue, saturation, and lightness.
pub(crate) fn design_model(num_outputs: usize) -> anyhow::Result<ModelDesigner> {
    Model::designer()
        .add_layer(InputSchema::new())?
        .add_layer(Weights::random(64, 1e-4))?
        .add_layer(ZeroNegative)?
        .add_layer(Weights::random(64, 1e-4))?
        .add_layer(ZeroNegative)?
        .add_layer(Weights::random(num_outputs, 1e-4))?
        .add_layer(OutputSchema::new())
}
