use zenuro_core::{Error, Result};

pub trait Backend {
    fn name(&self) -> &str;
    fn add(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>>;
    fn sub(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>>;
    fn mul(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>>;
    fn div(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>>;
    fn sum(&self, a: &[f32]) -> Result<f32>;
    fn max(&self, a: &[f32]) -> Result<f32>;
    fn matmul(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>>;
    fn softmax(&self, a: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>>;
}

#[derive(Debug, Clone, Default)]
pub struct CpuBackend;

impl CpuBackend {
    pub fn new() -> Self {
        Self
    }

    fn binary_op<F>(a: &[f32], b: &[f32], op: F) -> Result<Vec<f32>>
    where
        F: Fn(f32, f32) -> f32,
    {
        if a.len() != b.len() {
            return Err(Error::ShapeMismatch {
                expected: vec![a.len()],
                got: vec![b.len()],
            });
        }
        Ok(a.iter().zip(b.iter()).map(|(&x, &y)| op(x, y)).collect())
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> &str {
        "cpu"
    }

    fn add(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        Self::binary_op(a, b, |x, y| x + y)
    }

    fn sub(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        Self::binary_op(a, b, |x, y| x - y)
    }

    fn mul(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        Self::binary_op(a, b, |x, y| x * y)
    }

    fn div(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        Self::binary_op(a, b, |x, y| x / y)
    }

    fn sum(&self, a: &[f32]) -> Result<f32> {
        if a.is_empty() {
            return Err(Error::EmptyTensor);
        }
        Ok(a.iter().sum())
    }

    fn max(&self, a: &[f32]) -> Result<f32> {
        if a.is_empty() {
            return Err(Error::EmptyTensor);
        }
        Ok(a.iter().copied().fold(f32::NEG_INFINITY, f32::max))
    }

    fn matmul(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
        if a.len() != m * k {
            return Err(Error::ShapeMismatch {
                expected: vec![m, k],
                got: vec![a.len()],
            });
        }
        if b.len() != k * n {
            return Err(Error::ShapeMismatch {
                expected: vec![k, n],
                got: vec![b.len()],
            });
        }
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for p in 0..k {
                let a_ip = a[i * k + p];
                for j in 0..n {
                    out[i * n + j] += a_ip * b[p * n + j];
                }
            }
        }
        Ok(out)
    }

    fn softmax(&self, a: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
        if rows == 0 || cols == 0 {
            return Err(Error::EmptyTensor);
        }
        if a.len() != rows * cols {
            return Err(Error::ShapeMismatch {
                expected: vec![rows, cols],
                got: vec![a.len()],
            });
        }
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let row = &a[r * cols..(r + 1) * cols];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for c in 0..cols {
                let e = (row[c] - max_v).exp();
                out[r * cols + c] = e;
                sum += e;
            }
            for c in 0..cols {
                out[r * cols + c] /= sum;
            }
        }
        Ok(out)
    }
}
