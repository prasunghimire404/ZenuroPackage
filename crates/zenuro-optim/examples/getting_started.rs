use zenuro_autograd::Var;
use zenuro_core::{Device, Result};
use zenuro_optim::{clip_grad_norm, AdamW, LrScheduler, Optimizer, StepLR};
use zenuro_tensor::Tensor;

fn main() -> Result<()> {
    let w = Var::param(Tensor::ones(&[2, 2]).on(Device::Cpu)?);
    let mut opt = AdamW::new(vec![w.clone()], 0.01).weight_decay(1e-2);
    let mut sched = StepLR::new(0.01, 10, 0.5);

    opt.zero_grad();
    let loss = w.mul(&w)?.sum_all();
    loss.backward()?;
    clip_grad_norm(&[w], 1.0)?;
    opt.step()?;
    sched.step(&mut opt);
    Ok(())
}
