use tutor_core::{data::DataSheet, graph::model::GraphModel, model::ColumnScore};

/// Trains a graph model until its loss stops improving, the same rule the layer based
/// `Model::train_until_stop_improvement` uses.
///
/// Runs epochs until `max_epoch_no_improve` epochs in a row fail to lower the best loss by at
/// least the `min_req_improve` fraction.  Every `report_every` epochs the loss and training scores
/// are printed, 0 never prints.  Gives the number of epochs run.
///
/// # Errors
/// * The rows cannot be encoded, or an epoch or evaluation fails.
pub fn train_until_stop_improvement(
    model: &mut GraphModel,
    data: &DataSheet,
    learning_rate: f32,
    batch_size: usize,
    min_req_improve: f32,
    max_epoch_no_improve: u32,
    report_every: u32
) -> anyhow::Result<u32> {
    let encoded = model.encode(data)?;
    let mut best_loss = f32::INFINITY;
    let mut epochs_without_improvement = 0;
    let mut epoch = 0;

    loop {
        let loss = model.train_encoded(&encoded, learning_rate, batch_size)?;
        epoch += 1;

        // only a big enough drop resets the count of epochs without improvement
        if loss < best_loss * (1.0 - min_req_improve) {
            best_loss = loss;
            epochs_without_improvement = 0;
        } else {
            epochs_without_improvement += 1;
        }

        if report_every > 0 && epoch % report_every == 0 {
            let scores = model.evaluate_encoded(&encoded)?;
            println!("Epoch {epoch}:  Loss {loss:.4}  {}", format_scores(&scores));
        }

        if epochs_without_improvement >= max_epoch_no_improve {
            if report_every > 0 {
                println!("Stopped at epoch {epoch}: loss plateaued at {best_loss:.4}");
            }
            return Ok(epoch);
        }
    }
}

/// Every column's score, separated by commas.
pub fn format_scores(scores: &[ColumnScore]) -> String {
    scores
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}
