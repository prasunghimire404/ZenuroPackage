use crate::{LayerKvCache, LayerNorm, MultiHeadAttention};
use zenuro_autograd::Var;
use zenuro_core::Result;
use zenuro_nn::{Dropout, Linear, Module, GELU};

pub struct FeedForward {
    pub fc1: Linear,
    pub act: GELU,
    pub drop: Dropout,
    pub fc2: Linear,
}

impl FeedForward {
    pub fn new(d_model: usize, d_ff: usize, dropout: f64, seed: Option<u64>) -> Result<Self> {
        let fc1 = match seed {
            Some(s) => Linear::with_seed(d_model, d_ff, s)?,
            None => Linear::new(d_model, d_ff)?,
        };
        let fc2 = match seed {
            Some(s) => Linear::with_seed(d_ff, d_model, s + 1)?,
            None => Linear::new(d_ff, d_model)?,
        };
        let drop = match seed {
            Some(s) => Dropout::with_seed(dropout, s + 2)?,
            None => Dropout::new(dropout)?,
        };
        Ok(Self {
            fc1,
            act: GELU,
            drop,
            fc2,
        })
    }
}

impl Module for FeedForward {
    fn forward(&self, x: &Var) -> Result<Var> {
        let h = self.fc1.forward(x)?;
        let h = self.act.forward(&h)?;
        let h = self.drop.forward(&h)?;
        self.fc2.forward(&h)
    }

    fn parameters(&self) -> Vec<Var> {
        let mut params = self.fc1.parameters();
        params.extend(self.fc2.parameters());
        params
    }

    fn train(&mut self) {
        self.drop.train();
    }

    fn eval(&mut self) {
        self.drop.eval();
    }
}

pub struct TransformerBlock {
    pub ln1: LayerNorm,
    pub attn: MultiHeadAttention,
    pub ln2: LayerNorm,
    pub ffn: FeedForward,
}

impl TransformerBlock {
    pub fn forward_with_cache(&self, x: &Var, cache: &mut LayerKvCache) -> Result<Var> {
        let h1 = x.add(&self.attn.forward_with_cache(&self.ln1.forward(x)?, cache)?)?;
        h1.add(&self.ffn.forward(&self.ln2.forward(&h1)?)?)
    }

    pub fn new(
        d_model: usize,
        n_heads: usize,
        d_ff: usize,
        dropout: f64,
        causal: bool,
        seed: Option<u64>,
    ) -> Result<Self> {
        Ok(Self {
            ln1: LayerNorm::new(d_model)?,
            attn: MultiHeadAttention::new(d_model, n_heads, causal, seed)?,
            ln2: LayerNorm::new(d_model)?,
            ffn: FeedForward::new(d_model, d_ff, dropout, seed.map(|s| s + 50))?,
        })
    }
}

impl Module for TransformerBlock {
    fn forward(&self, x: &Var) -> Result<Var> {
        let h1 = x.add(&self.attn.forward(&self.ln1.forward(x)?)?)?;
        h1.add(&self.ffn.forward(&self.ln2.forward(&h1)?)?)
    }

    fn parameters(&self) -> Vec<Var> {
        let mut params = self.ln1.parameters();
        params.extend(self.attn.parameters());
        params.extend(self.ln2.parameters());
        params.extend(self.ffn.parameters());
        params
    }

    fn train(&mut self) {
        self.attn.train();
        self.ffn.train();
    }

    fn eval(&mut self) {
        self.attn.eval();
        self.ffn.eval();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_autograd::gradcheck;
    use zenuro_core::{Device, Tolerance};
    use zenuro_tensor::Tensor;

    #[test]
    fn transformer_block_forward_and_gradcheck() {
        let mut block = TransformerBlock::new(4, 2, 8, 0.0, true, Some(42)).unwrap();
        block.to(Device::Cpu).unwrap();

        let x = Var::new(
            Tensor::rand(&[1, 3, 4], Some(9)).on(Device::Cpu).unwrap(),
            true,
        );
        let tol = Tolerance {
            atol: 1e-5,
            rtol: 1e-4,
        };
        gradcheck(&[&x], |xs| block.forward(xs[0]), 1e-6, tol).unwrap();
    }
}
