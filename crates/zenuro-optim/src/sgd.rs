use crate::Optimizer;
use zenuro_autograd::Var;
use zenuro_core::Result;
use zenuro_tensor::Tensor;

pub struct SGD {
    params: Vec<Var>,
    lr: f64,
    momentum: f64,
    weight_decay: f64,
    velocities: Vec<Option<Tensor>>,
}

impl SGD {
    pub fn new(params: Vec<Var>, lr: f64) -> Self {
        let len = params.len();
        Self {
            params,
            lr,
            momentum: 0.0,
            weight_decay: 0.0,
            velocities: vec![None; len],
        }
    }

    pub fn momentum(mut self, momentum: f64) -> Self {
        self.momentum = momentum;
        self
    }

    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }
}

impl Optimizer for SGD {
    fn step(&mut self) -> Result<()> {
        for (i, param) in self.params.iter().enumerate() {
            let Some(mut grad) = param.grad() else {
                continue;
            };
            let data = param.data();

            if self.weight_decay != 0.0 {
                grad = grad.add(&data.mul_scalar(self.weight_decay))?;
            }

            let update = if self.momentum != 0.0 {
                let v = match &self.velocities[i] {
                    Some(prev_v) => prev_v.mul_scalar(self.momentum).add(&grad)?,
                    None => grad,
                };
                self.velocities[i] = Some(v.clone());
                v
            } else {
                grad
            };

            let new_data = data.sub(&update.mul_scalar(self.lr))?;
            param.set_data(new_data)?;
        }
        Ok(())
    }

    fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }

    fn lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::{Device, Tolerance};

    #[test]
    fn sgd_and_momentum_hand_computed() {
        let p = Var::param(
            Tensor::from_vec(vec![2.0, -4.0], &[2])
                .unwrap()
                .on(Device::Cpu)
                .unwrap(),
        );
        let loss = p.mul(&p).unwrap().sum_all();
        loss.backward().unwrap();

        let mut opt = SGD::new(vec![p.clone()], 0.1).momentum(0.5);
        opt.step().unwrap();
        let tol = Tolerance::F64_DEFAULT;
        assert!(tol.is_close(p.data().as_slice()[0], 1.6));
        assert!(tol.is_close(p.data().as_slice()[1], -3.2));

        opt.zero_grad();
        let loss2 = p.mul(&p).unwrap().sum_all();
        loss2.backward().unwrap();
        opt.step().unwrap();
        assert!(tol.is_close(p.data().as_slice()[0], 1.08));
        assert!(tol.is_close(p.data().as_slice()[1], -2.16));
    }
}
