use std::time::Instant;

use anyhow::Context;
use clap::{Parser, ValueEnum};
use tutor_core::graph::{designer::GraphDesigner, model::GraphModel};

use crate::data_set::DataSet;

#[cfg(test)]
mod comparison;
pub mod data_set;
mod execute_app;

#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
pub struct Args {
    #[arg(long, default_value = "train")]
    mode: Mode,
    #[arg(short, long, default_value = "iris")]
    data_set: DataSet,
    #[arg(short, long)]
    model: Option<String>
}

#[derive(Clone, Copy, ValueEnum, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Mode {
    Train,
    Execute,
    Design
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    let (mut train, test) = args.data_set.load_data().await?;

    match args.mode {
        Mode::Train => {
            // build a graph fitted to the training rows, round tripped through json so a design
            // that cannot be saved fails here
            let design = args
                .data_set
                .design_model(&train)?;
            let mut model = GraphDesigner::deserialize(&design.serialize()?)?
                .build(&train)
                .context("failed to build the graph design")?;
            model.train_until_stop_improvement(&train, 0.05, 32, 1e-4, 50)?;
            let test_len = test.iter().count();

            let start_time = Instant::now();
            let evaluation = model.evaluate(&test)?;
            let duration = start_time.elapsed();

            println!("Final scores: {evaluation}");
            println!(
                "Took {} ns to run {} predictions or {} ns/prediction",
                duration.as_nanos(), test_len,
                duration.as_nanos() / test_len as u128
            );

            // save the trained model, skipped when no path is given such as for test runs
            if let Some(model_path) = args.model {
                std::fs::write(&model_path, model.serialize()?)
                    .with_context(|| format!("failed to write model to {model_path}"))?;
            }
        },
        Mode::Design => {
            // write the untrained design for the model editor, by default into the editor's designs
            let path = match args.model {
                Some(path) => path,
                None => {
                    let name = args.data_set
                        .to_possible_value()
                        .context("the data set has no name")?;
                    format!("../editor/designs/{}.tutordesign", name.get_name())
                }
            };
            std::fs::write(&path, args.data_set.design_file(&train)?)
                .with_context(|| format!("failed to write the design to {path}"))?;
            println!("Wrote {path}");
        },
        Mode::Execute => {
            let model_path = args
                .model
                .context("--model is required to execute a saved model")?;
            let saved_model = std::fs::read_to_string(&model_path)
                .with_context(|| format!("failed to read model from {model_path}"))?;
            let model = GraphModel::deserialize(&saved_model)
                .with_context(|| format!("failed to load the graph model in {model_path}"))?;

            train.merge(test)?;
            let data_len = train.iter().count();
            let start_time = Instant::now();
            let evaluation = model.evaluate(&train)?;
            let duration = start_time.elapsed();

            println!("Scores: {evaluation}");
            println!(
                "Took {} ns to run {} predictions or {} ns/prediction",
                duration.as_nanos(), data_len,
                duration.as_nanos() / data_len as u128
            );

            // let the user try the model on their own inputs
            execute_app::run(model, &train)?;
        }
    }

    Ok(())
}
