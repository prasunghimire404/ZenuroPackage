use thiserror::Error;

/// Structured error type returned by `zenuro-data` sources, limits, readers, and transforms.
#[derive(Debug, Error)]
pub enum DataError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("{format} parse error{}: {message}", offset.map(|o| format!(" at byte {o}")).unwrap_or_default())]
    Parse {
        format: &'static str,
        offset: Option<usize>,
        message: String,
    },

    #[error("unsupported {format} feature: {feature}")]
    Unsupported {
        format: &'static str,
        feature: String,
    },

    #[error("shape mismatch: expected {expected:?}, got {got:?}")]
    ShapeMismatch {
        expected: Vec<usize>,
        got: Vec<usize>,
    },

    #[error("{limit} limit exceeded: max {max}, actual {actual}")]
    LimitExceeded {
        limit: &'static str,
        max: usize,
        actual: usize,
    },
}

pub type DataResult<T> = std::result::Result<T, DataError>;

impl From<DataError> for zenuro_core::Error {
    fn from(err: DataError) -> Self {
        match err {
            DataError::ShapeMismatch { expected, got } => {
                zenuro_core::Error::ShapeMismatch { expected, got }
            }
            other => zenuro_core::Error::InvalidConfig(other.to_string()),
        }
    }
}
