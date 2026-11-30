use tutor_core::{
    data::{DataSheet, DataStorage, DataType, Role, Schema},
    designer::ModelDesigner,
    hgface::{self, HGDataSet, HGValidationRules},
    layers::{input_schema::InputSchema, output_schema::OutputSchema, weights::Weights, zero_neg::ZeroNegative},
    model::Model
};

/// The columns of the census data sheet: every person's details as integer or enum inputs, and
/// their `income` band as an enum output.  `fnlwgt` is left out, as it is a sampling weight for
/// the census rather than a detail of the person.
pub(crate) fn schema() -> Schema {
    let mut schema = Schema::new();
    schema.push("workclass", Role::Input, DataType::Enum);
    schema.push("education", Role::Input, DataType::Enum);
    schema.push("education.num", Role::Input, DataType::Integer);
    schema.push("marital.status", Role::Input, DataType::Enum);
    schema.push("occupation", Role::Input, DataType::Enum);
    schema.push("relationship", Role::Input, DataType::Enum);
    schema.push("race", Role::Input, DataType::Enum);
    schema.push("sex", Role::Input, DataType::Enum);
    schema.push("capital.gain", Role::Input, DataType::Integer);
    schema.push("capital.loss", Role::Input, DataType::Integer);
    schema.push("hours.per.week", Role::Input, DataType::Integer);
    schema.push("native.country", Role::Input, DataType::Enum);
    schema.push("income", Role::Output, DataType::Enum);
    schema.push("age", Role::Output, DataType::Integer);
    return schema;
}

/// Loads the census data set from hugging face, with every 5th row held back for validation.
///
/// Rows containing a `?`, which the data set uses for a missing value, are skipped.
pub(crate) async fn load_data() -> anyhow::Result<(DataSheet, DataSheet)> {
    let data_set = HGDataSet::new(
        "scikit-learn".into(),
        "adult-census-income".into(),
        Some(schema()),
        vec!["adult.csv".into()],
        HGValidationRules::Interval { interval: 5 }
    );
    let (training, validation) = hgface::load_data_set(data_set).await?;
    Ok((drop_missing(training), drop_missing(validation)))
}

/// Removes every row holding a `?` value.  The census only uses `?` in enum columns, so they parse
/// as an option and can be filtered after loading.
fn drop_missing(sheet: DataSheet) -> DataSheet {
    let missing = DataStorage::Enum("?".into());
    sheet
        .partition(|row| !row.contains(&missing))
        .0
}

/// Builds an untrained model shaped for this data set.
///
/// Uses a single 32 wide ReLU hidden layer.
///
/// # Parameters
/// * num_outputs: Number of income bands the model chooses between.
///
/// # Errors
/// * A layer cannot be added to the design.
pub(crate) fn design_model(num_outputs: usize) -> anyhow::Result<ModelDesigner> {
    Model::designer()
        .add_layer(InputSchema::new())?
        .add_layer(Weights::random(64, 3e-3))?
        .add_layer(ZeroNegative)?
        .add_layer(Weights::random(num_outputs, 3e-3))?
        .add_layer(OutputSchema::new())
}
