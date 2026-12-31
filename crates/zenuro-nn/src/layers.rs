use crate::init::kaiming_normal;
use crate::Module;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::f64::consts::PI;
use std::sync::Mutex;
use zenuro_autograd::Var;
use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

pub struct Linear {
    pub weight: Var,
    pub bias: Option<Var>,
}

impl Linear {
    pub fn new(in_features: usize, out_features: usize) -> Result<Self> {
        Self::create(in_features, out_features, true, None)
    }

    pub fn with_seed(in_features: usize, out_features: usize, seed: u64) -> Result<Self> {
        Self::create(in_features, out_features, true, Some(seed))
    }

    pub fn without_bias(
        in_features: usize,
        out_features: usize,
        seed: Option<u64>,
    ) -> Result<Self> {
        Self::create(in_features, out_features, false, seed)
    }

    fn create(
        in_features: usize,
        out_features: usize,
        use_bias: bool,
        seed: Option<u64>,
    ) -> Result<Self> {
        if in_features == 0 || out_features == 0 {
            return Err(Error::InvalidConfig(
                "Linear in_features and out_features must be > 0".into(),
            ));
        }
        let w = kaiming_normal(&[out_features, in_features], in_features, seed);
        let dev = w.device();
        let weight = Var::param(w);
        let bias = if use_bias {
            Some(Var::param(Tensor::zeros(&[out_features]).on(dev)?))
        } else {
            None
        };
        Ok(Self { weight, bias })
    }
}

impl Module for Linear {
    fn forward(&self, x: &Var) -> Result<Var> {
        let wt = self.weight.t()?;
        let out = x.matmul(&wt)?;
        match &self.bias {
            Some(b) => out.add(b),
            None => Ok(out),
        }
    }

    fn parameters(&self) -> Vec<Var> {
        let mut params = vec![self.weight.clone()];
        if let Some(b) = &self.bias {
            params.push(b.clone());
        }
        params
    }
}

pub struct ReLU;

impl Module for ReLU {
    fn forward(&self, x: &Var) -> Result<Var> {
        Ok(x.relu())
    }
}

pub struct Sigmoid;

impl Module for Sigmoid {
    fn forward(&self, x: &Var) -> Result<Var> {
        Ok(x.sigmoid())
    }
}

pub struct Tanh;

impl Module for Tanh {
    fn forward(&self, x: &Var) -> Result<Var> {
        Ok(x.tanh())
    }
}

pub struct Softmax {
    pub axis: usize,
}

impl Softmax {
    pub fn new(axis: usize) -> Self {
        Self { axis }
    }
}

impl Module for Softmax {
    fn forward(&self, x: &Var) -> Result<Var> {
        x.softmax(self.axis)
    }
}

pub struct GELU;

impl Module for GELU {
    fn forward(&self, x: &Var) -> Result<Var> {
        let coeff = (2.0 / PI).sqrt();
        let x3 = x.mul(x)?.mul(x)?;
        let inner = x.add(&x3.mul_scalar(0.044715))?.mul_scalar(coeff);
        let gate = inner.tanh().add_scalar(1.0);
        Ok(x.mul(&gate)?.mul_scalar(0.5))
    }
}

pub struct Dropout {
    p: f64,
    training: bool,
    rng: Mutex<Option<StdRng>>,
}

impl Dropout {
    pub fn new(p: f64) -> Result<Self> {
        if !(0.0..1.0).contains(&p) {
            return Err(Error::InvalidConfig(
                "Dropout probability must be in [0.0, 1.0)".into(),
            ));
        }
        Ok(Self {
            p,
            training: true,
            rng: Mutex::new(None),
        })
    }

    pub fn with_seed(p: f64, seed: u64) -> Result<Self> {
        let mut d = Self::new(p)?;
        d.rng = Mutex::new(Some(StdRng::seed_from_u64(seed)));
        Ok(d)
    }
}

impl Module for Dropout {
    fn forward(&self, x: &Var) -> Result<Var> {
        if !self.training || self.p == 0.0 {
            return Ok(x.clone());
        }

        let shape = x.shape();
        let n: usize = shape.iter().product();
        let scale = 1.0 / (1.0 - self.p);
        let mut guard = self.rng.lock().unwrap();
        let mask_vals: Vec<f64> = match guard.as_mut() {
            Some(rng) => (0..n)
                .map(|_| {
                    if rng.gen::<f64>() >= self.p {
                        scale
                    } else {
                        0.0
                    }
                })
                .collect(),
            None => {
                let mut rng = rand::thread_rng();
                (0..n)
                    .map(|_| {
                        if rng.gen::<f64>() >= self.p {
                            scale
                        } else {
                            0.0
                        }
                    })
                    .collect()
            }
        };

        let mask = Var::from_tensor(Tensor::from_vec(mask_vals, &shape)?.on(x.device())?);
        x.mul(&mask)
    }

    fn train(&mut self) {
        self.training = true;
    }

    fn eval(&mut self) {
        self.training = false;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

pub struct Embedding {
    pub weight: Var,
    pub num_embeddings: usize,
    pub embedding_dim: usize,
}

impl Embedding {
    pub fn new(num_embeddings: usize, embedding_dim: usize) -> Result<Self> {
        Self::create(num_embeddings, embedding_dim, None)
    }

    pub fn with_seed(num_embeddings: usize, embedding_dim: usize, seed: u64) -> Result<Self> {
        Self::create(num_embeddings, embedding_dim, Some(seed))
    }

    fn create(num_embeddings: usize, embedding_dim: usize, seed: Option<u64>) -> Result<Self> {
        if num_embeddings == 0 || embedding_dim == 0 {
            return Err(Error::InvalidConfig(
                "Embedding num_embeddings and embedding_dim must be > 0".into(),
            ));
        }
        let w = Tensor::randn(&[num_embeddings, embedding_dim], seed).mul_scalar(0.02);
        Ok(Self {
            weight: Var::param(w),
            num_embeddings,
            embedding_dim,
        })
    }

    pub fn forward_ids(&self, ids: &[usize], out_prefix_shape: &[usize]) -> Result<Var> {
        let w_data = self.weight.data();
        let w_slice = w_data.as_slice();
        let mut out_vals = Vec::with_capacity(ids.len() * self.embedding_dim);
        for &id in ids {
            if id >= self.num_embeddings {
                return Err(Error::OutOfBounds {
                    index: id,
                    len: self.num_embeddings,
                });
            }
            let start = id * self.embedding_dim;
            out_vals.extend_from_slice(&w_slice[start..start + self.embedding_dim]);
        }

        let mut out_shape = out_prefix_shape.to_vec();
        out_shape.push(self.embedding_dim);
        let out = Tensor::from_vec(out_vals, &out_shape)?.on(w_data.device())?;

        let vocab = self.num_embeddings;
        let dim = self.embedding_dim;
        let ids_owned = ids.to_vec();
        let req = self.weight.requires_grad();

        Ok(Var::from_custom_op(
            out,
            vec![self.weight.clone()],
            move |g| {
                if !req {
                    return Ok(vec![None]);
                }
                let g_slice = g.as_slice();
                let mut dw = vec![0.0; vocab * dim];
                for (pos, &id) in ids_owned.iter().enumerate() {
                    let g_off = pos * dim;
                    let w_off = id * dim;
                    for j in 0..dim {
                        dw[w_off + j] += g_slice[g_off + j];
                    }
                }
                let grad_t = Tensor::from_vec(dw, &[vocab, dim])?.on(g.device())?;
                Ok(vec![Some(grad_t)])
            },
        ))
    }
}

impl Module for Embedding {
    fn forward(&self, x: &Var) -> Result<Var> {
        let data = x.data();
        let ids: Vec<usize> = data.as_slice().iter().map(|&v| v as usize).collect();
        self.forward_ids(&ids, data.shape())
    }

    fn parameters(&self) -> Vec<Var> {
        vec![self.weight.clone()]
    }
}
