use crate::Optimizer;
use zenuro_autograd::Var;
use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

struct AdamCore {
    params: Vec<Var>,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    decoupled_wd: bool,
    step_count: usize,
    m: Vec<Option<Tensor>>,
    v: Vec<Option<Tensor>>,
}

impl AdamCore {
    fn new(params: Vec<Var>, lr: f64, decoupled_wd: bool) -> Self {
        let len = params.len();
        Self {
            params,
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            decoupled_wd,
            step_count: 0,
            m: vec![None; len],
            v: vec![None; len],
        }
    }

    fn step_impl(&mut self) -> Result<()> {
        if self.eps <= 0.0 {
            return Err(Error::InvalidConfig("Adam eps must be positive".into()));
        }
        self.step_count += 1;
        let t = self.step_count as i32;
        let bias_corr1 = 1.0 - self.beta1.powi(t);
        let bias_corr2 = 1.0 - self.beta2.powi(t);

        for (i, param) in self.params.iter().enumerate() {
            let Some(mut grad) = param.grad() else {
                continue;
            };
            let mut data = param.data();

            if self.weight_decay != 0.0 {
                if self.decoupled_wd {
                    data = data.mul_scalar(1.0 - self.lr * self.weight_decay);
                } else {
                    grad = grad.add(&data.mul_scalar(self.weight_decay))?;
                }
            }

            let m_t = match &self.m[i] {
                Some(prev_m) => prev_m
                    .mul_scalar(self.beta1)
                    .add(&grad.mul_scalar(1.0 - self.beta1))?,
                None => grad.mul_scalar(1.0 - self.beta1),
            };
            let grad_sq = grad.mul(&grad)?;
            let v_t = match &self.v[i] {
                Some(prev_v) => prev_v
                    .mul_scalar(self.beta2)
                    .add(&grad_sq.mul_scalar(1.0 - self.beta2))?,
                None => grad_sq.mul_scalar(1.0 - self.beta2),
            };

            let m_hat = m_t.div_scalar(bias_corr1)?;
            let v_hat = v_t.div_scalar(bias_corr2)?;
            let denom = v_hat.sqrt()?.add_scalar(self.eps);
            let step_update = m_hat.div(&denom)?.mul_scalar(self.lr);

            self.m[i] = Some(m_t);
            self.v[i] = Some(v_t);
            param.set_data(data.sub(&step_update)?)?;
        }
        Ok(())
    }

    fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }
}

pub struct Adam {
    core: AdamCore,
}

impl Adam {
    pub fn new(params: Vec<Var>, lr: f64) -> Self {
        Self {
            core: AdamCore::new(params, lr, false),
        }
    }

    pub fn betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.core.beta1 = beta1;
        self.core.beta2 = beta2;
        self
    }

    pub fn eps(mut self, eps: f64) -> Self {
        self.core.eps = eps;
        self
    }

    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.core.weight_decay = weight_decay;
        self
    }
}

impl Optimizer for Adam {
    fn step(&mut self) -> Result<()> {
        self.core.step_impl()
    }

    fn zero_grad(&self) {
        self.core.zero_grad();
    }

    fn lr(&self) -> f64 {
        self.core.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.core.lr = lr;
    }
}

pub struct AdamW {
    core: AdamCore,
}

impl AdamW {
    pub fn new(params: Vec<Var>, lr: f64) -> Self {
        Self {
            core: AdamCore::new(params, lr, true),
        }
    }

    pub fn betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.core.beta1 = beta1;
        self.core.beta2 = beta2;
        self
    }

    pub fn eps(mut self, eps: f64) -> Self {
        self.core.eps = eps;
        self
    }

    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.core.weight_decay = weight_decay;
        self
    }
}

impl Optimizer for AdamW {
    fn step(&mut self) -> Result<()> {
        self.core.step_impl()
    }

    fn zero_grad(&self) {
        self.core.zero_grad();
    }

    fn lr(&self) -> f64 {
        self.core.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.core.lr = lr;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::{Device, Tolerance};

    #[test]
    fn adam_and_adamw_steps() {
        let p1 = Var::param(
            Tensor::from_vec(vec![1.0], &[1])
                .unwrap()
                .on(Device::Cpu)
                .unwrap(),
        );
        let p2 = Var::param(
            Tensor::from_vec(vec![1.0], &[1])
                .unwrap()
                .on(Device::Cpu)
                .unwrap(),
        );

        let l1 = p1.mul(&p1).unwrap().sum_all();
        l1.backward().unwrap();
        let l2 = p2.mul(&p2).unwrap().sum_all();
        l2.backward().unwrap();

        let mut adam = Adam::new(vec![p1.clone()], 0.1);
        let mut adamw = AdamW::new(vec![p2.clone()], 0.1).weight_decay(0.2);

        adam.step().unwrap();
        adamw.step().unwrap();

        let tol = Tolerance::F32_DEFAULT;
        assert!(tol.is_close(p1.data().item().unwrap(), 0.9));
        assert!(tol.is_close(p2.data().item().unwrap(), 0.88));
    }
}
