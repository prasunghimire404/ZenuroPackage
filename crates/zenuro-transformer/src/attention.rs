use zenuro_autograd::Var;
use zenuro_core::{Device, Error, Result};
use zenuro_nn::{Linear, Module};
use zenuro_tensor::Tensor;

/// Creates an upper-triangular causal attention bias `[1, 1, seq_len, seq_len]` (`0.0` allowed, `-1e9` masked).
pub fn causal_mask(seq_len: usize, device: Device) -> Result<Tensor> {
    if seq_len == 0 {
        return Err(Error::EmptyTensor);
    }
    let mut data = vec![0.0; seq_len * seq_len];
    for i in 0..seq_len {
        for j in (i + 1)..seq_len {
            data[i * seq_len + j] = -1e9;
        }
    }
    Tensor::from_vec(data, &[1, 1, seq_len, seq_len])?.on(device)
}

pub fn scaled_dot_product_attention(
    q: &Var,
    k: &Var,
    v: &Var,
    mask: Option<&Tensor>,
) -> Result<Var> {
    let q_ndim = q.ndim();
    let k_ndim = k.ndim();
    if q_ndim < 2 || k_ndim < 2 {
        return Err(Error::ShapeMismatch {
            expected: vec![2],
            got: vec![q_ndim, k_ndim],
        });
    }
    let d_k = q.shape()[q_ndim - 1];
    let kt = k.transpose(k_ndim - 2, k_ndim - 1)?;
    let mut scores = q.matmul(&kt)?.div_scalar((d_k as f64).sqrt())?;
    if let Some(m) = mask {
        let m_var = Var::from_tensor(m.clone());
        scores = scores.add(&m_var)?;
    }
    let weights = scores.softmax(scores.ndim() - 1)?;
    weights.matmul(v)
}

pub struct MultiHeadAttention {
    pub d_model: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub causal: bool,
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub out_proj: Linear,
}

#[derive(Debug, Clone, Default)]
pub struct LayerKvCache {
    pub k: Option<Tensor>,
    pub v: Option<Tensor>,
}

impl MultiHeadAttention {
    pub fn forward_with_cache(&self, x: &Var, cache: &mut LayerKvCache) -> Result<Var> {
        let shape = x.shape();
        if shape.len() != 3 || shape[2] != self.d_model {
            return Err(Error::ShapeMismatch {
                expected: vec![0, 0, self.d_model],
                got: shape,
            });
        }
        let (batch, seq_len, _) = (shape[0], shape[1], shape[2]);
        let q = self
            .q_proj
            .forward(x)?
            .reshape(&[batch, seq_len, self.n_heads, self.head_dim])?
            .transpose(1, 2)?;
        let k_new = self
            .k_proj
            .forward(x)?
            .reshape(&[batch, seq_len, self.n_heads, self.head_dim])?
            .transpose(1, 2)?
            .data();
        let v_new = self
            .v_proj
            .forward(x)?
            .reshape(&[batch, seq_len, self.n_heads, self.head_dim])?
            .transpose(1, 2)?
            .data();

        let (k_all, v_all) = match (&cache.k, &cache.v) {
            (Some(prev_k), Some(prev_v)) => (
                zenuro_tensor::cat(&[prev_k, &k_new], 2)?,
                zenuro_tensor::cat(&[prev_v, &v_new], 2)?,
            ),
            _ => (k_new, v_new),
        };
        cache.k = Some(k_all.clone());
        cache.v = Some(v_all.clone());

        let mask = if self.causal && seq_len > 1 {
            Some(causal_mask(seq_len, x.device())?)
        } else {
            None
        };
        let attn = scaled_dot_product_attention(
            &q,
            &Var::from_tensor(k_all),
            &Var::from_tensor(v_all),
            mask.as_ref(),
        )?;
        let merged = attn
            .transpose(1, 2)?
            .reshape(&[batch, seq_len, self.d_model])?;
        self.out_proj.forward(&merged)
    }

    pub fn new(d_model: usize, n_heads: usize, causal: bool, seed: Option<u64>) -> Result<Self> {
        if d_model == 0 || n_heads == 0 || !d_model.is_multiple_of(n_heads) {
            return Err(Error::InvalidConfig(format!(
                "d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )));
        }
        let head_dim = d_model / n_heads;
        let mk = |offset: u64| -> Result<Linear> {
            match seed {
                Some(s) => Linear::with_seed(d_model, d_model, s + offset),
                None => Linear::new(d_model, d_model),
            }
        };
        Ok(Self {
            d_model,
            n_heads,
            head_dim,
            causal,
            q_proj: mk(0)?,
            k_proj: mk(10)?,
            v_proj: mk(20)?,
            out_proj: mk(30)?,
        })
    }
}

impl Module for MultiHeadAttention {
    fn forward(&self, x: &Var) -> Result<Var> {
        let shape = x.shape();
        if shape.len() != 3 || shape[2] != self.d_model {
            return Err(Error::ShapeMismatch {
                expected: vec![0, 0, self.d_model],
                got: shape,
            });
        }
        let (batch, seq_len, _) = (shape[0], shape[1], shape[2]);

        let q = self
            .q_proj
            .forward(x)?
            .reshape(&[batch, seq_len, self.n_heads, self.head_dim])?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape(&[batch, seq_len, self.n_heads, self.head_dim])?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape(&[batch, seq_len, self.n_heads, self.head_dim])?
            .transpose(1, 2)?;

        let mask = if self.causal {
            Some(causal_mask(seq_len, x.device())?)
        } else {
            None
        };

        let attn = scaled_dot_product_attention(&q, &k, &v, mask.as_ref())?;
        let merged = attn
            .transpose(1, 2)?
            .reshape(&[batch, seq_len, self.d_model])?;
        self.out_proj.forward(&merged)
    }

    fn parameters(&self) -> Vec<Var> {
        let mut params = self.q_proj.parameters();
        params.extend(self.k_proj.parameters());
        params.extend(self.v_proj.parameters());
        params.extend(self.out_proj.parameters());
        params
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_autograd::gradcheck;
    use zenuro_core::Tolerance;

    #[test]
    fn attention_and_mha_gradcheck() {
        let tol = Tolerance {
            atol: 1e-5,
            rtol: 1e-4,
        };
        let q = Var::new(
            Tensor::rand(&[1, 2, 3, 4], Some(1))
                .on(Device::Cpu)
                .unwrap(),
            true,
        );
        let k = Var::new(
            Tensor::rand(&[1, 2, 3, 4], Some(2))
                .on(Device::Cpu)
                .unwrap(),
            true,
        );
        let v = Var::new(
            Tensor::rand(&[1, 2, 3, 4], Some(3))
                .on(Device::Cpu)
                .unwrap(),
            true,
        );
        let mask = causal_mask(3, Device::Cpu).unwrap();

        gradcheck(
            &[&q, &k, &v],
            |xs| scaled_dot_product_attention(xs[0], xs[1], xs[2], Some(&mask)),
            1e-6,
            tol,
        )
        .unwrap();

        let mut mha = MultiHeadAttention::new(4, 2, true, Some(10)).unwrap();
        mha.to(Device::Cpu).unwrap();
        let x = Var::new(
            Tensor::rand(&[2, 3, 4], Some(5)).on(Device::Cpu).unwrap(),
            true,
        );
        gradcheck(&[&x], |xs| mha.forward(xs[0]), 1e-6, tol).unwrap();
    }
}
