use zenuro_core::{Error, Result};

#[derive(Debug, Clone, PartialEq)]
pub struct Vector {
    data: Vec<f64>,
}

impl Vector {
    pub fn new(data: Vec<f64>) -> Self {
        Self { data }
    }

    pub fn from_slice(data: &[f64]) -> Self {
        Self {
            data: data.to_vec(),
        }
    }

    pub fn zeros(len: usize) -> Self {
        Self {
            data: vec![0.0; len],
        }
    }

    pub fn ones(len: usize) -> Self {
        Self {
            data: vec![1.0; len],
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    #[inline]
    pub fn into_vec(self) -> Vec<f64> {
        self.data
    }

    pub fn get(&self, index: usize) -> Result<f64> {
        self.data.get(index).copied().ok_or(Error::OutOfBounds {
            index,
            len: self.data.len(),
        })
    }

    pub fn add(&self, other: &Self) -> Result<Self> {
        if self.len() != other.len() {
            return Err(Error::ShapeMismatch {
                expected: vec![self.len()],
                got: vec![other.len()],
            });
        }
        Ok(Self::new(
            self.data
                .iter()
                .zip(other.data.iter())
                .map(|(a, b)| a + b)
                .collect(),
        ))
    }

    pub fn sub(&self, other: &Self) -> Result<Self> {
        if self.len() != other.len() {
            return Err(Error::ShapeMismatch {
                expected: vec![self.len()],
                got: vec![other.len()],
            });
        }
        Ok(Self::new(
            self.data
                .iter()
                .zip(other.data.iter())
                .map(|(a, b)| a - b)
                .collect(),
        ))
    }

    pub fn scale(&self, alpha: f64) -> Self {
        Self::new(self.data.iter().map(|v| v * alpha).collect())
    }

    pub fn dot(&self, other: &Self) -> Result<f64> {
        dot(&self.data, &other.data)
    }

    pub fn norm_l1(&self) -> f64 {
        norm_l1(&self.data)
    }

    pub fn norm(&self) -> f64 {
        norm_l2(&self.data)
    }
}

pub fn dot(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(Error::ShapeMismatch {
            expected: vec![a.len()],
            got: vec![b.len()],
        });
    }
    Ok(a.iter().zip(b.iter()).map(|(x, y)| x * y).sum())
}

pub fn norm_l1(x: &[f64]) -> f64 {
    x.iter().map(|v| v.abs()).sum()
}

pub fn norm_l2(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

pub fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) -> Result<()> {
    if x.len() != y.len() {
        return Err(Error::ShapeMismatch {
            expected: vec![x.len()],
            got: vec![y.len()],
        });
    }
    for (xi, yi) in x.iter().zip(y.iter_mut()) {
        *yi += alpha * xi;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use zenuro_core::Tolerance;

    #[test]
    fn dot_and_norms() {
        let tol = Tolerance::F64_DEFAULT;
        let a = [3.0, 4.0];
        let b = [2.0, -1.0];

        assert!(tol.is_close(dot(&a, &b).unwrap(), 2.0));
        assert!(tol.is_close(norm_l1(&b), 3.0));
        assert!(tol.is_close(norm_l2(&a), 5.0));
    }

    #[test]
    fn vector_type_ops() {
        let tol = Tolerance::F64_DEFAULT;
        let z = Vector::zeros(3);
        let o = Vector::ones(3);
        assert_eq!(z.as_slice(), &[0.0, 0.0, 0.0]);
        assert_eq!(o.as_slice(), &[1.0, 1.0, 1.0]);

        let a = Vector::from_slice(&[3.0, 4.0]);
        let b = Vector::from_slice(&[2.0, -1.0]);
        assert_eq!(a.add(&b).unwrap().as_slice(), &[5.0, 3.0]);
        assert_eq!(a.sub(&b).unwrap().as_slice(), &[1.0, 5.0]);
        assert_eq!(a.scale(2.0).as_slice(), &[6.0, 8.0]);
        assert!(tol.is_close(a.dot(&b).unwrap(), 2.0));
        assert!(tol.is_close(a.norm(), 5.0));
        assert!(a.add(&o).is_err());
    }

    #[test]
    fn axpy_updates_in_place() {
        let tol = Tolerance::F64_DEFAULT;
        let x = [1.0, 2.0, 3.0];
        let mut y = [10.0, 20.0, 30.0];

        axpy(2.0, &x, &mut y).unwrap();
        assert!(tol.is_close(y[0], 12.0));
        assert!(tol.is_close(y[1], 24.0));
        assert!(tol.is_close(y[2], 36.0));
    }

    #[test]
    fn shape_mismatch_returns_error() {
        assert!(dot(&[1.0, 2.0], &[1.0]).is_err());
    }

    proptest! {
        #[test]
        fn vector_algebraic_identities(
            xs in prop::collection::vec(-100.0f64..100.0, 1..16),
            alpha in -10.0f64..10.0
        ) {
            let n = xs.len();
            let u = Vector::new(xs.clone());
            let v = Vector::from_slice(&vec![1.5; n]);
            let tol = Tolerance::F64_DEFAULT;

            let uv = u.add(&v).unwrap();
            let vu = v.add(&u).unwrap();
            for (a, b) in uv.as_slice().iter().zip(vu.as_slice().iter()) {
                prop_assert!(tol.is_close(*a, *b));
            }

            prop_assert!(tol.is_close(u.dot(&v).unwrap(), v.dot(&u).unwrap()));
            prop_assert!(u.dot(&v).unwrap().abs() <= u.norm() * v.norm() + 1e-9);

            let lhs = uv.scale(alpha);
            let rhs = u.scale(alpha).add(&v.scale(alpha)).unwrap();
            for (a, b) in lhs.as_slice().iter().zip(rhs.as_slice().iter()) {
                prop_assert!(tol.is_close(*a, *b));
            }
        }
    }
}
