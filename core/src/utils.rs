use std::path::Path;

use getset::Getters;
use sha2::{Digest, Sha256};
use tokio::{fs::File, io::{AsyncReadExt, BufReader}};

/// How well a model predicts one output column: the fraction of rows predicted correctly for an
/// enum column, or the mean absolute error in the column's units for a decimal or integer column.
///
/// Variants:
/// * Accuracy: The `column`'s name and the `accuracy`, from 0 to 1, of an enum column.
/// * MeanAbsoluteError: The `column`'s name and the average `error`, in the column's units, of a
///   decimal or integer column.
#[derive(Clone, Debug, PartialEq)]
pub enum ColumnScore {
    Accuracy { column: String, accuracy: f32 },
    MeanAbsoluteError { column: String, error: f32 }
}

impl std::fmt::Display for ColumnScore {
    /// Writes the column's name and score, accuracy as a percentage.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Accuracy { column, accuracy } => write!(f, "{column} accuracy {:.2}%", accuracy * 100.0),
            Self::MeanAbsoluteError { column, error } => write!(f, "{column} mean absolute error {error:.3}")
        }
    }
}

/// The scores of every output column of a model over a set of rows, from `Model::evaluate`.
///
/// Fields:
/// * columns: The score of every output column, output node by output node.
#[derive(Getters, Clone, Debug, PartialEq)]
pub struct Evaluation {
    #[getset(get = "pub")]
    columns: Vec<ColumnScore>
}

impl Evaluation {
    /// Wraps every output column's score, output node by output node.
    pub fn new(columns: Vec<ColumnScore>) -> Self { Self { columns } }
}

impl std::fmt::Display for Evaluation {
    /// Writes every column's score, separated by commas.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, score) in self.columns.iter().enumerate() {
            if i > 0 { write!(f, ", ")?; }
            write!(f, "{score}")?;
        }
        Ok(())
    }
}

/// Take the sha256 file hash of a file at a given path
pub async fn sha256_local_file<P: AsRef<Path>>(path: P) -> anyhow::Result<String> {
    let file = File::open(path).await?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();

    // stream the file in chunks into the hasher
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }

    // finalize and format as a lowercase hex string
    let hash = hasher.finalize();
    Ok(hash.iter().map(|b| format!("{b:02x}")).collect())
}
