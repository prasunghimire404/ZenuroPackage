use crate::Device;
use serde::{Deserialize, Serialize};

/// Fixed numerical tolerance policy used across tests and comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Tolerance {
    /// Absolute tolerance (`|a - b| <= atol`).
    pub atol: f64,
    /// Relative tolerance (`|a - b| <= rtol * |b|`).
    pub rtol: f64,
}

impl Tolerance {
    /// Default tolerance for `f32` operations.
    pub const F32_DEFAULT: Self = Self {
        atol: 1e-5,
        rtol: 1e-4,
    };

    /// Default tolerance for `f64` operations.
    pub const F64_DEFAULT: Self = Self {
        atol: 1e-10,
        rtol: 1e-8,
    };

    /// Checks whether `actual` is close to `expected` under `|a - b| <= atol + rtol * |b|`.
    #[inline]
    pub fn is_close(&self, actual: f64, expected: f64) -> bool {
        if actual.is_nan() || expected.is_nan() {
            return false;
        }
        (actual - expected).abs() <= self.atol + self.rtol * expected.abs()
    }
}

impl Default for Tolerance {
    fn default() -> Self {
        Self::F32_DEFAULT
    }
}

/// Reproducibility metadata recorded for experiments and checkpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunConfig {
    /// Random seed for deterministic initialization and shuffling.
    pub seed: u64,
    /// Target compute device policy (`Auto` by default).
    pub device: Device,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            device: Device::Auto,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tolerance_check() {
        let tol = Tolerance::F32_DEFAULT;
        assert!(tol.is_close(0.300001, 0.3));
        assert!(!tol.is_close(0.31, 0.3));
        assert!(!tol.is_close(f64::NAN, 0.3));
    }
}
