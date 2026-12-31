use crate::Vector;
use rayon::prelude::*;
use zenuro_core::{Error, Result};

#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    data: Vec<f64>,
    rows: usize,
    cols: usize,
}

impl Matrix {
    pub fn new(data: Vec<f64>, rows: usize, cols: usize) -> Result<Self> {
        if data.len() != rows * cols {
            return Err(Error::ShapeMismatch {
                expected: vec![rows, cols],
                got: vec![data.len()],
            });
        }
        Ok(Self { data, rows, cols })
    }

    pub fn from_slice(data: &[f64], rows: usize, cols: usize) -> Result<Self> {
        Self::new(data.to_vec(), rows, cols)
    }

    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            data: vec![0.0; rows * cols],
            rows,
            cols,
        }
    }

    pub fn ones(rows: usize, cols: usize) -> Self {
        Self {
            data: vec![1.0; rows * cols],
            rows,
            cols,
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut data = vec![0.0; n * n];
        for i in 0..n {
            data[i * n + i] = 1.0;
        }
        Self {
            data,
            rows: n,
            cols: n,
        }
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.rows {
            return Err(Error::OutOfBounds {
                index: row,
                len: self.rows,
            });
        }
        if col >= self.cols {
            return Err(Error::OutOfBounds {
                index: col,
                len: self.cols,
            });
        }
        Ok(self.data[row * self.cols + col])
    }

    pub fn set(&mut self, row: usize, col: usize, val: f64) -> Result<()> {
        if row >= self.rows {
            return Err(Error::OutOfBounds {
                index: row,
                len: self.rows,
            });
        }
        if col >= self.cols {
            return Err(Error::OutOfBounds {
                index: col,
                len: self.cols,
            });
        }
        self.data[row * self.cols + col] = val;
        Ok(())
    }

    pub fn add(&self, other: &Self) -> Result<Self> {
        if self.shape() != other.shape() {
            return Err(Error::ShapeMismatch {
                expected: vec![self.rows, self.cols],
                got: vec![other.rows, other.cols],
            });
        }
        let data = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a + b)
            .collect();
        Self::new(data, self.rows, self.cols)
    }

    pub fn sub(&self, other: &Self) -> Result<Self> {
        if self.shape() != other.shape() {
            return Err(Error::ShapeMismatch {
                expected: vec![self.rows, self.cols],
                got: vec![other.rows, other.cols],
            });
        }
        let data = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a - b)
            .collect();
        Self::new(data, self.rows, self.cols)
    }

    pub fn scale(&self, alpha: f64) -> Self {
        Self {
            data: self.data.iter().map(|v| v * alpha).collect(),
            rows: self.rows,
            cols: self.cols,
        }
    }

    pub fn transpose(&self) -> Result<Self> {
        let data = transpose(&self.data, self.rows, self.cols)?;
        Self::new(data, self.cols, self.rows)
    }

    pub fn matmul(&self, other: &Self) -> Result<Self> {
        if self.cols != other.rows {
            return Err(Error::ShapeMismatch {
                expected: vec![self.rows, self.cols],
                got: vec![other.rows, other.cols],
            });
        }
        let data = matmul(&self.data, &other.data, self.rows, self.cols, other.cols)?;
        Self::new(data, self.rows, other.cols)
    }

    pub fn matvec(&self, x: &Vector) -> Result<Vector> {
        if self.cols != x.len() {
            return Err(Error::ShapeMismatch {
                expected: vec![self.cols],
                got: vec![x.len()],
            });
        }
        let data = matvec(&self.data, x.as_slice(), self.rows, self.cols)?;
        Ok(Vector::new(data))
    }

    /// Solves `A * x = b` via Gaussian elimination with partial pivoting.
    pub fn solve(&self, b: &Vector) -> Result<Vector> {
        if self.rows != self.cols {
            return Err(Error::ShapeMismatch {
                expected: vec![self.rows, self.rows],
                got: vec![self.rows, self.cols],
            });
        }
        let n = self.rows;
        if n == 0 {
            return Err(Error::EmptyTensor);
        }
        if b.len() != n {
            return Err(Error::ShapeMismatch {
                expected: vec![n],
                got: vec![b.len()],
            });
        }

        let mut a = self.data.clone();
        let mut rhs = b.as_slice().to_vec();

        for col in 0..n {
            let mut pivot_row = col;
            let mut max_val = a[col * n + col].abs();
            for r in (col + 1)..n {
                let v = a[r * n + col].abs();
                if v > max_val {
                    max_val = v;
                    pivot_row = r;
                }
            }
            if max_val < 1e-12 {
                return Err(Error::NumericalError("matrix is singular".into()));
            }
            if pivot_row != col {
                for j in col..n {
                    a.swap(col * n + j, pivot_row * n + j);
                }
                rhs.swap(col, pivot_row);
            }

            let pivot = a[col * n + col];
            for r in (col + 1)..n {
                let factor = a[r * n + col] / pivot;
                for j in col..n {
                    a[r * n + j] -= factor * a[col * n + j];
                }
                rhs[r] -= factor * rhs[col];
            }
        }

        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = rhs[i];
            for j in (i + 1)..n {
                sum -= a[i * n + j] * x[j];
            }
            x[i] = sum / a[i * n + i];
        }
        Ok(Vector::new(x))
    }

    /// Computes `A^-1` via Gauss-Jordan elimination with partial pivoting.
    pub fn inverse(&self) -> Result<Self> {
        if self.rows != self.cols {
            return Err(Error::ShapeMismatch {
                expected: vec![self.rows, self.rows],
                got: vec![self.rows, self.cols],
            });
        }
        let n = self.rows;
        if n == 0 {
            return Err(Error::EmptyTensor);
        }

        let mut a = self.data.clone();
        let mut inv = Self::identity(n).data;

        for col in 0..n {
            let mut pivot_row = col;
            let mut max_val = a[col * n + col].abs();
            for r in (col + 1)..n {
                let v = a[r * n + col].abs();
                if v > max_val {
                    max_val = v;
                    pivot_row = r;
                }
            }
            if max_val < 1e-12 {
                return Err(Error::NumericalError("matrix is singular".into()));
            }
            if pivot_row != col {
                for j in 0..n {
                    a.swap(col * n + j, pivot_row * n + j);
                    inv.swap(col * n + j, pivot_row * n + j);
                }
            }

            let pivot = a[col * n + col];
            for j in 0..n {
                a[col * n + j] /= pivot;
                inv[col * n + j] /= pivot;
            }

            for r in 0..n {
                if r != col {
                    let factor = a[r * n + col];
                    for j in 0..n {
                        a[r * n + j] -= factor * a[col * n + j];
                        inv[r * n + j] -= factor * inv[col * n + j];
                    }
                }
            }
        }

        Self::new(inv, n, n)
    }
}

pub fn transpose(a: &[f64], rows: usize, cols: usize) -> Result<Vec<f64>> {
    if a.len() != rows * cols {
        return Err(Error::ShapeMismatch {
            expected: vec![rows * cols],
            got: vec![a.len()],
        });
    }
    let mut out = vec![0.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = a[r * cols + c];
        }
    }
    Ok(out)
}

pub fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Result<Vec<f64>> {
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

    let mut out = vec![0.0; m * n];
    if m == 0 || k == 0 || n == 0 {
        return Ok(out);
    }

    const BLOCK: usize = 32;
    if m * k * n < 128 * 128 * 128 {
        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            let out_row = &mut out[i * n..(i + 1) * n];
            for (p, &a_ip) in a_row.iter().enumerate() {
                let b_row = &b[p * n..(p + 1) * n];
                for j in 0..n {
                    out_row[j] += a_ip * b_row[j];
                }
            }
        }
        return Ok(out);
    }

    out.par_chunks_mut(BLOCK * n)
        .enumerate()
        .for_each(|(block_idx, out_chunk)| {
            let i0 = block_idx * BLOCK;
            let i_end = (i0 + BLOCK).min(m);
            for p0 in (0..k).step_by(BLOCK) {
                let p_end = (p0 + BLOCK).min(k);
                for j0 in (0..n).step_by(BLOCK) {
                    let j_end = (j0 + BLOCK).min(n);
                    for i in i0..i_end {
                        let out_row = &mut out_chunk[(i - i0) * n..(i - i0 + 1) * n];
                        for p in p0..p_end {
                            let a_ip = a[i * k + p];
                            let b_row = &b[p * n..(p + 1) * n];
                            for j in j0..j_end {
                                out_row[j] += a_ip * b_row[j];
                            }
                        }
                    }
                }
            }
        });

    Ok(out)
}

pub fn matvec(a: &[f64], x: &[f64], rows: usize, cols: usize) -> Result<Vec<f64>> {
    matmul(a, x, rows, cols, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use zenuro_core::Tolerance;

    #[test]
    fn transpose_works() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let t = transpose(&a, 2, 3).unwrap();
        assert_eq!(t, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn matmul_and_matvec_work() {
        let tol = Tolerance::F64_DEFAULT;
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let c = matmul(&a, &b, 2, 3, 2).unwrap();

        assert!(tol.is_close(c[0], 58.0));
        assert!(tol.is_close(c[1], 64.0));
        assert!(tol.is_close(c[2], 139.0));
        assert!(tol.is_close(c[3], 154.0));

        let v = [1.0, 0.0, -1.0];
        let mv = matvec(&a, &v, 2, 3).unwrap();
        assert!(tol.is_close(mv[0], -2.0));
        assert!(tol.is_close(mv[1], -2.0));
    }

    #[test]
    fn matrix_constructors_solve_and_inverse() {
        let tol = Tolerance::F64_DEFAULT;
        let id = Matrix::identity(2);
        assert_eq!(id.as_slice(), &[1.0, 0.0, 0.0, 1.0]);
        assert_eq!(Matrix::zeros(2, 2).as_slice(), &[0.0; 4]);
        assert_eq!(Matrix::ones(2, 2).as_slice(), &[1.0; 4]);

        let a = Matrix::from_slice(&[4.0, 7.0, 2.0, 6.0], 2, 2).unwrap();
        let b = Vector::from_slice(&[1.0, 2.0]);
        let x = a.solve(&b).unwrap();
        // 4*(-0.8) + 7*(0.6) = 1.0, 2*(-0.8) + 6*(0.6) = 2.0
        assert!(tol.is_close(x.as_slice()[0], -0.8));
        assert!(tol.is_close(x.as_slice()[1], 0.6));

        let inv = a.inverse().unwrap();
        assert!(tol.is_close(inv.get(0, 0).unwrap(), 0.6));
        assert!(tol.is_close(inv.get(0, 1).unwrap(), -0.7));
        assert!(tol.is_close(inv.get(1, 0).unwrap(), -0.2));
        assert!(tol.is_close(inv.get(1, 1).unwrap(), 0.4));

        let prod = a.matmul(&inv).unwrap();
        for (p, e) in prod.as_slice().iter().zip(id.as_slice().iter()) {
            assert!(tol.is_close(*p, *e));
        }

        let singular = Matrix::from_slice(&[1.0, 2.0, 2.0, 4.0], 2, 2).unwrap();
        assert!(singular.inverse().is_err());
        assert!(singular.solve(&b).is_err());
        let rect = Matrix::ones(2, 3);
        assert!(rect.inverse().is_err());
        assert!(rect.solve(&b).is_err());
    }

    proptest! {
        #[test]
        fn matrix_algebraic_identities(
            a_vals in prop::collection::vec(-20.0f64..20.0, 6),
            b_vals in prop::collection::vec(-20.0f64..20.0, 6)
        ) {
            let tol = Tolerance::F64_DEFAULT;
            let a = Matrix::new(a_vals, 2, 3).unwrap();
            let b = Matrix::new(b_vals, 3, 2).unwrap();
            let id2 = Matrix::identity(2);

            let att = a.transpose().unwrap().transpose().unwrap();
            for (x, y) in a.as_slice().iter().zip(att.as_slice().iter()) {
                prop_assert!(tol.is_close(*x, *y));
            }

            let ab_t = a.matmul(&b).unwrap().transpose().unwrap();
            let bt_at = b.transpose().unwrap().matmul(&a.transpose().unwrap()).unwrap();
            for (x, y) in ab_t.as_slice().iter().zip(bt_at.as_slice().iter()) {
                prop_assert!(tol.is_close(*x, *y));
            }

            let ia = id2.matmul(&a).unwrap();
            for (x, y) in a.as_slice().iter().zip(ia.as_slice().iter()) {
                prop_assert!(tol.is_close(*x, *y));
            }
        }

        #[test]
        fn matrix_inverse_and_solve_property(
            d0 in 1.0f64..10.0,
            d1 in 1.0f64..10.0,
            off in -0.4f64..0.4,
            b0 in -10.0f64..10.0,
            b1 in -10.0f64..10.0
        ) {
            let tol = Tolerance::F64_DEFAULT;
            let a = Matrix::from_slice(&[d0, off, off, d1], 2, 2).unwrap();
            let b = Vector::from_slice(&[b0, b1]);

            let x = a.solve(&b).unwrap();
            let ax = a.matvec(&x).unwrap();
            prop_assert!(tol.is_close(ax.as_slice()[0], b0));
            prop_assert!(tol.is_close(ax.as_slice()[1], b1));

            let inv = a.inverse().unwrap();
            let prod = a.matmul(&inv).unwrap();
            let id = Matrix::identity(2);
            for (p, e) in prod.as_slice().iter().zip(id.as_slice().iter()) {
                prop_assert!(tol.is_close(*p, *e));
            }
        }
    }
}
