use crate::{DType, Device};
use thiserror::Error;

/// Unified error enum returned across all Zenuro crates.
///
/// Re-exported as `zenuro::Error` in the umbrella crate.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum ZenuroError {
    #[error("shape mismatch: expected {expected:?}, got {got:?}")]
    ShapeMismatch {
        expected: Vec<usize>,
        got: Vec<usize>,
    },

    #[error("cannot broadcast shapes {lhs:?} and {rhs:?}")]
    BroadcastError { lhs: Vec<usize>, rhs: Vec<usize> },

    #[error("invalid axis {axis} for tensor with {ndim} dimensions")]
    InvalidAxis { axis: usize, ndim: usize },

    #[error("index {index} out of bounds for dimension of length {len}")]
    OutOfBounds { index: usize, len: usize },

    #[error("dtype mismatch: expected {expected}, got {got}")]
    DTypeMismatch { expected: DType, got: DType },

    #[error("unsupported dtype for operation: {0}")]
    UnsupportedDType(DType),

    #[error("device mismatch: expected {expected}, got {got}")]
    DeviceMismatch { expected: Device, got: Device },

    #[error("requested device {device} is unavailable: {reason}")]
    DeviceUnavailable { device: Device, reason: String },

    #[error("operation requires non-empty tensor")]
    EmptyTensor,

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("numerical error: {0}")]
    NumericalError(String),
}

/// Top-level error alias matching `zenuro::Error`.
pub type Error = ZenuroError;

/// Standard `Result` alias for Zenuro operations.
pub type Result<T> = std::result::Result<T, ZenuroError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_messages_are_clear() {
        let err = Error::DeviceUnavailable {
            device: Device::gpu(0),
            reason: "no compatible GPU driver detected".into(),
        };
        assert_eq!(
            err.to_string(),
            "requested device gpu:0 is unavailable: no compatible GPU driver detected"
        );
    }
}
