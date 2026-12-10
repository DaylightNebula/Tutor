use tutor_core::{
    data::{DataSheet, DataStorage, DataType, Role, Schema},
    graph::design::DesignGraph,
    hgface::{self, HGDataSet, HGValidationRules},
    nodes::{
        combine::Combine, inputs::Input, outputs::Output, splitter::Splitter, weights::Weights,
        zero_neg::ZeroNegative
    }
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
    schema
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

/// Builds an untrained graph with a single 64 wide ReLU hidden layer, its scores split between
/// the age and the income.
pub(crate) fn design_model() -> anyhow::Result<DesignGraph> {
    let mut graph = DesignGraph::default();

    // inputs are combined in column index order, which sorts columns by name
    let columns = [
        ("capital.gain", DataType::Integer),
        ("capital.loss", DataType::Integer),
        ("education", DataType::Enum),
        ("education.num", DataType::Integer),
        ("hours.per.week", DataType::Integer),
        ("marital.status", DataType::Enum),
        ("native.country", DataType::Enum),
        ("occupation", DataType::Enum),
        ("race", DataType::Enum),
        ("relationship", DataType::Enum),
        ("sex", DataType::Enum),
        ("workclass", DataType::Enum)
    ];
    let mut inputs = Vec::with_capacity(columns.len());
    for (column, data_type) in columns {
        let input = graph.add(Input::new(column.to_string(), data_type))?;
        inputs.push((input, Input::output()));
    }
    let combiner = graph.add(Combine::new(&inputs))?;

    // one hidden layer, then 1 score for the age and 2 for the income bands
    let hidden = graph.add(Weights::new(64, 3e-3, (combiner, Combine::output())))?;
    let relu = graph.add(ZeroNegative::new((hidden, Weights::output())))?;
    let scores = graph.add(Weights::new(3, 3e-3, (relu, ZeroNegative::output())))?;

    // split the scores between the outputs, in column index order
    let outputs = vec![
        ("age".to_string(), DataType::Integer),
        ("income".to_string(), DataType::Enum)
    ];
    let splitter = graph.add(Splitter::new(outputs.clone(), (scores, Weights::output())))?;
    for (index, (column, data_type)) in outputs.into_iter().enumerate() {
        graph.add(Output::new(column, data_type, (splitter, Splitter::output(index))))?;
    }

    Ok(graph)
}
