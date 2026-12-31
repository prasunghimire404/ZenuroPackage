use zenuro_autograd::Var;
use zenuro_core::{Error, Result};
use zenuro_nn::Module;
use zenuro_tensor::Tensor;

pub struct LayerNorm {
    pub gamma: Var,
    pub beta: Var,
    pub normalized_dim: usize,
    pub eps: f64,
}

impl LayerNorm {
    pub fn new(normalized_dim: usize) -> Result<Self> {
        if normalized_dim == 0 {
            return Err(Error::InvalidConfig(
                "LayerNorm normalized_dim must be > 0".into(),
            ));
        }
        Ok(Self {
            gamma: Var::param(Tensor::ones(&[normalized_dim])),
            beta: Var::param(Tensor::zeros(&[normalized_dim])),
            normalized_dim,
            eps: 1e-5,
        })
    }

    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }
}

impl Module for LayerNorm {
    fn forward(&self, x: &Var) -> Result<Var> {
        let ndim = x.ndim();
        if ndim == 0 {
            return Err(Error::ShapeMismatch {
                expected: vec![self.normalized_dim],
                got: x.shape(),
            });
        }
        let last = ndim - 1;
        if x.shape()[last] != self.normalized_dim {
            return Err(Error::ShapeMismatch {
                expected: vec![self.normalized_dim],
                got: vec![x.shape()[last]],
            });
        }
        let mean = x.mean(last, true)?;
        let centered = x.sub(&mean)?;
        let var = centered.mul(&centered)?.mean(last, true)?;
        let std = var.add_scalar(self.eps).sqrt()?;
        let norm = centered.div(&std)?;
        norm.mul(&self.gamma)?.add(&self.beta)
    }

    fn parameters(&self) -> Vec<Var> {
        vec![self.gamma.clone(), self.beta.clone()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_autograd::gradcheck;
    use zenuro_core::{Device, Tolerance};

    #[test]
    fn layer_norm_stats_and_gradcheck() {
        let mut ln = LayerNorm::new(4).unwrap();
        ln.to(Device::Cpu).unwrap();

        let x = Var::new(
            Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.0, 2.0, 5.0], &[2, 4])
                .unwrap()
                .on(Device::Cpu)
                .unwrap(),
            true,
        );
        let y = ln.forward(&x).unwrap();
        assert_eq!(y.shape(), &[2, 4]);

        let row_means = y.data().mean(1, false).unwrap();
        assert!(Tolerance::F64_DEFAULT.is_close(row_means.as_slice()[0], 0.0));
        assert!(Tolerance::F64_DEFAULT.is_close(row_means.as_slice()[1], 0.0));

        let tol = Tolerance {
            atol: 1e-5,
            rtol: 1e-4,
        };
        gradcheck(
            &[&x, &ln.gamma, &ln.beta],
            |xs| {
                let mean = xs[0].mean(1, true)?;
                let centered = xs[0].sub(&mean)?;
                let var = centered.mul(&centered)?.mean(1, true)?;
                let std = var.add_scalar(1e-5).sqrt()?;
                centered.div(&std)?.mul(xs[1])?.add(xs[2])
            },
            1e-6,
            tol,
        )
        .unwrap();
    }
}
