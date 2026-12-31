use crate::Optimizer;
use std::f64::consts::PI;

pub trait LrScheduler {
    fn step(&mut self, optimizer: &mut dyn Optimizer) -> f64;
    fn current_lr(&self) -> f64;
}

pub struct StepLR {
    base_lr: f64,
    step_size: usize,
    gamma: f64,
    step_count: usize,
    current: f64,
}

impl StepLR {
    pub fn new(base_lr: f64, step_size: usize, gamma: f64) -> Self {
        Self {
            base_lr,
            step_size: step_size.max(1),
            gamma,
            step_count: 0,
            current: base_lr,
        }
    }
}

impl LrScheduler for StepLR {
    fn step(&mut self, optimizer: &mut dyn Optimizer) -> f64 {
        self.step_count += 1;
        let exp = (self.step_count / self.step_size) as i32;
        self.current = self.base_lr * self.gamma.powi(exp);
        optimizer.set_lr(self.current);
        self.current
    }

    fn current_lr(&self) -> f64 {
        self.current
    }
}

pub struct CosineAnnealingLR {
    base_lr: f64,
    min_lr: f64,
    t_max: usize,
    step_count: usize,
    current: f64,
}

impl CosineAnnealingLR {
    pub fn new(base_lr: f64, t_max: usize, min_lr: f64) -> Self {
        Self {
            base_lr,
            min_lr,
            t_max: t_max.max(1),
            step_count: 0,
            current: base_lr,
        }
    }
}

impl LrScheduler for CosineAnnealingLR {
    fn step(&mut self, optimizer: &mut dyn Optimizer) -> f64 {
        self.step_count += 1;
        let t = self.step_count.min(self.t_max) as f64;
        let t_max = self.t_max as f64;
        self.current =
            self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + (PI * t / t_max).cos());
        optimizer.set_lr(self.current);
        self.current
    }

    fn current_lr(&self) -> f64 {
        self.current
    }
}

pub struct WarmupLR {
    start_lr: f64,
    target_lr: f64,
    warmup_steps: usize,
    step_count: usize,
    current: f64,
}

impl WarmupLR {
    pub fn new(start_lr: f64, target_lr: f64, warmup_steps: usize) -> Self {
        Self {
            start_lr,
            target_lr,
            warmup_steps,
            step_count: 0,
            current: if warmup_steps == 0 {
                target_lr
            } else {
                start_lr
            },
        }
    }
}

impl LrScheduler for WarmupLR {
    fn step(&mut self, optimizer: &mut dyn Optimizer) -> f64 {
        self.step_count += 1;
        if self.warmup_steps == 0 || self.step_count >= self.warmup_steps {
            self.current = self.target_lr;
        } else {
            let frac = (self.step_count as f64) / (self.warmup_steps as f64);
            self.current = self.start_lr + frac * (self.target_lr - self.start_lr);
        }
        optimizer.set_lr(self.current);
        self.current
    }

    fn current_lr(&self) -> f64 {
        self.current
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SGD;
    use zenuro_autograd::Var;
    use zenuro_core::{Device, Tolerance};
    use zenuro_tensor::Tensor;

    #[test]
    fn schedulers_update_lr() {
        let p = Var::param(
            Tensor::from_vec(vec![1.0], &[1])
                .unwrap()
                .on(Device::Cpu)
                .unwrap(),
        );
        let mut opt = SGD::new(vec![p], 0.1);
        let mut step_lr = StepLR::new(0.1, 2, 0.5);
        assert!(Tolerance::F64_DEFAULT.is_close(step_lr.step(&mut opt), 0.1));
        assert!(Tolerance::F64_DEFAULT.is_close(step_lr.step(&mut opt), 0.05));

        let mut cos_lr = CosineAnnealingLR::new(0.1, 2, 0.0);
        assert!(Tolerance::F64_DEFAULT.is_close(cos_lr.step(&mut opt), 0.05));
        assert!(Tolerance::F64_DEFAULT.is_close(cos_lr.step(&mut opt), 0.0));

        let mut warmup = WarmupLR::new(0.0, 0.1, 2);
        assert!(Tolerance::F64_DEFAULT.is_close(warmup.step(&mut opt), 0.05));
        assert!(Tolerance::F64_DEFAULT.is_close(warmup.step(&mut opt), 0.1));
    }
}
