use crate::traits::{check_2d, Transformer};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OneHotEncoder {
    pub categories: Vec<Vec<i64>>,
    pub fitted: bool,
}

impl OneHotEncoder {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Transformer for OneHotEncoder {
    fn fit(&mut self, x: &Tensor) -> Result<()> {
        let (rows, cols) = check_2d(x)?;
        let data = x.as_slice();
        let mut categories = Vec::with_capacity(cols);
        for c in 0..cols {
            let mut set = BTreeSet::new();
            for r in 0..rows {
                set.insert(data[r * cols + c].round() as i64);
            }
            categories.push(set.into_iter().collect());
        }
        self.categories = categories;
        self.fitted = true;
        Ok(())
    }

    fn transform(&self, x: &Tensor) -> Result<Tensor> {
        if !self.fitted {
            return Err(Error::InvalidConfig("OneHotEncoder is not fitted".into()));
        }
        let (rows, cols) = check_2d(x)?;
        if cols != self.categories.len() {
            return Err(Error::ShapeMismatch {
                expected: vec![rows, self.categories.len()],
                got: vec![rows, cols],
            });
        }
        let total_out_cols: usize = self.categories.iter().map(Vec::len).sum();
        let mut out = vec![0.0; rows * total_out_cols];
        let data = x.as_slice();

        for r in 0..rows {
            let mut col_offset = 0;
            for (c, cats) in self.categories.iter().enumerate() {
                let val = data[r * cols + c].round() as i64;
                if let Some(pos) = cats.iter().position(|&cat| cat == val) {
                    out[r * total_out_cols + col_offset + pos] = 1.0;
                } else {
                    return Err(Error::InvalidConfig(format!(
                        "unknown category {val} in column {c}"
                    )));
                }
                col_offset += cats.len();
            }
        }

        Tensor::from_vec(out, &[rows, total_out_cols])?.on(x.device())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LabelEncoder {
    pub classes: Vec<String>,
    pub fitted: bool,
}

impl LabelEncoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn fit(&mut self, labels: &[&str]) -> Result<()> {
        if labels.is_empty() {
            return Err(Error::EmptyTensor);
        }
        let mut set = BTreeSet::new();
        for &lbl in labels {
            set.insert(lbl.to_string());
        }
        self.classes = set.into_iter().collect();
        self.fitted = true;
        Ok(())
    }

    pub fn transform(&self, labels: &[&str]) -> Result<Vec<usize>> {
        if !self.fitted {
            return Err(Error::InvalidConfig("LabelEncoder is not fitted".into()));
        }
        let mut out = Vec::with_capacity(labels.len());
        for &lbl in labels {
            let idx = self
                .classes
                .iter()
                .position(|c| c == lbl)
                .ok_or_else(|| Error::InvalidConfig(format!("unknown label '{lbl}'")))?;
            out.push(idx);
        }
        Ok(out)
    }

    pub fn fit_transform(&mut self, labels: &[&str]) -> Result<Vec<usize>> {
        self.fit(labels)?;
        self.transform(labels)
    }

    pub fn inverse_transform(&self, encoded: &[usize]) -> Result<Vec<String>> {
        if !self.fitted {
            return Err(Error::InvalidConfig("LabelEncoder is not fitted".into()));
        }
        let mut out = Vec::with_capacity(encoded.len());
        for &idx in encoded {
            if idx >= self.classes.len() {
                return Err(Error::OutOfBounds {
                    index: idx,
                    len: self.classes.len(),
                });
            }
            out.push(self.classes[idx].clone());
        }
        Ok(out)
    }

    pub fn transform_to_tensor(&self, labels: &[&str]) -> Result<Tensor> {
        let ids = self.transform(labels)?;
        let vals: Vec<f64> = ids.into_iter().map(|i| i as f64).collect();
        let len = vals.len();
        Tensor::from_vec(vals, &[len, 1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::Device;

    #[test]
    fn encoders_roundtrip() {
        let mut le = LabelEncoder::new();
        let ids = le.fit_transform(&["cat", "dog", "cat", "bird"]).unwrap();
        assert_eq!(ids, vec![1, 2, 1, 0]);
        assert_eq!(
            le.inverse_transform(&ids).unwrap(),
            vec!["cat", "dog", "cat", "bird"]
        );

        let x = Tensor::from_vec(vec![0.0, 1.0, 2.0, 0.0], &[2, 2])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();
        let mut ohe = OneHotEncoder::new();
        let enc = ohe.fit_transform(&x).unwrap();
        assert_eq!(enc.shape(), &[2, 4]);
        assert_eq!(enc.as_slice(), &[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]);
    }
}
