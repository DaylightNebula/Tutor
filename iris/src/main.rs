use std::time::Instant;

use anyhow::Context;
use clap::{Parser, ValueEnum};
use nebfs::{File, VirtualFile, WriteMode};
use tutor_core::graph::model::ModelGraph;

use crate::data_set::{DataSet, train_to_plateau};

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
            // design a graph, then convert it into a model fitted to the training rows
            let design = args
                .data_set
                .design_model()?;
            let mut model = ModelGraph::from_design_graph(&design, &train)
                .context("failed to convert the graph design")?;

            let start_time = Instant::now();
            let (epochs, best_loss) = train_to_plateau(&mut model, &train, 0.05, 32, 1e-4, 50)?;
            println!(
                "Stopped at epoch {epochs}: loss plateaued at {best_loss:.4}, training took {} ms",
                start_time.elapsed().as_millis()
            );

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
                VirtualFile::from(model_path.as_str())
                    .write_string(&serde_json::to_string(&model)?, WriteMode::CREATE_IF_NOT_EXISTS)
                    .await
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
            VirtualFile::from(path.as_str())
                .write_string(&args.data_set.design_file()?, WriteMode::CREATE_IF_NOT_EXISTS)
                .await
                .with_context(|| format!("failed to write the design to {path}"))?;
            println!("Wrote {path}");
        },
        Mode::Execute => {
            let model_path = args
                .model
                .context("--model is required to execute a saved model")?;
            let saved_model = VirtualFile::from(model_path.as_str())
                .read_string(None)
                .await
                .with_context(|| format!("failed to read model from {model_path}"))?;
            let model: ModelGraph = serde_json::from_str(&saved_model)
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
