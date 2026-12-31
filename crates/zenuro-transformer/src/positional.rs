use zenuro_autograd::Var;
use zenuro_core::{Device, Error, Result};
use zenuro_nn::Module;
use zenuro_tensor::Tensor;

pub fn sinusoidal_positional_encoding(
    max_seq_len: usize,
    d_model: usize,
    device: Device,
) -> Result<Tensor> {
    if max_seq_len == 0 || d_model == 0 {
        return Err(Error::InvalidConfig(
            "positional encoding dimensions must be > 0".into(),
        ));
    }
    let mut data = vec![0.0; max_seq_len * d_model];
    for pos in 0..max_seq_len {
        for i in 0..d_model {
            let div_term = (10000.0_f64).powf(((2 * (i / 2)) as f64) / (d_model as f64));
            let angle = (pos as f64) / div_term;
            data[pos * d_model + i] = if i % 2 == 0 { angle.sin() } else { angle.cos() };
        }
    }
    Tensor::from_vec(data, &[1, max_seq_len, d_model])?.on(device)
}

pub struct PositionalEncoding {
    table: Tensor,
    pub max_seq_len: usize,
    pub d_model: usize,
}

impl PositionalEncoding {
    pub fn new(max_seq_len: usize, d_model: usize, device: Device) -> Result<Self> {
        let table = sinusoidal_positional_encoding(max_seq_len, d_model, device)?;
        Ok(Self {
            table,
            max_seq_len,
            d_model,
        })
    }
}

impl Module for PositionalEncoding {
    fn forward(&self, x: &Var) -> Result<Var> {
        let shape = x.shape();
        if shape.len() != 3 || shape[2] != self.d_model {
            return Err(Error::ShapeMismatch {
                expected: vec![0, 0, self.d_model],
                got: shape,
            });
        }
        let seq_len = shape[1];
        if seq_len > self.max_seq_len {
            return Err(Error::OutOfBounds {
                index: seq_len,
                len: self.max_seq_len,
            });
        }
        let pe = self.table.slice(1, 0, seq_len, 1)?;
        x.add(&Var::from_tensor(pe))
    }

    fn to(&mut self, device: Device) -> Result<()> {
        self.table = self.table.to_device(device)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positional_encoding_adds_correctly() {
        let pe = PositionalEncoding::new(16, 8, Device::Cpu).unwrap();
        let x = Var::new(Tensor::zeros(&[2, 5, 8]).on(Device::Cpu).unwrap(), false);
        let y = pe.forward(&x).unwrap();
        assert_eq!(y.shape(), &[2, 5, 8]);
        assert!((y.data().get(&[0, 0, 0]).unwrap() - 0.0).abs() < 1e-12);
        assert!((y.data().get(&[0, 0, 1]).unwrap() - 1.0).abs() < 1e-12);
    }
}
