use zenuro_autograd::Var;
use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

/// Scales all parameter gradients so the global L2 norm does not exceed `max_norm`.
pub fn clip_grad_norm(params: &[Var], max_norm: f64) -> Result<f64> {
    if max_norm <= 0.0 {
        return Err(Error::InvalidConfig(
            "max_norm must be positive in clip_grad_norm".into(),
        ));
    }

    let mut total_sq = 0.0;
    for p in params {
        if let Some(g) = p.grad() {
            total_sq += g.as_slice().iter().map(|&v| v * v).sum::<f64>();
        }
    }
    let total_norm = total_sq.sqrt();

    if total_norm > max_norm {
        let scale = max_norm / (total_norm + 1e-12);
        for p in params {
            if let Some(g) = p.grad() {
                let clipped = g.mul_scalar(scale);
                set_grad(p, clipped)?;
            }
        }
    }

    Ok(total_norm)
}

pub fn clip_grad_value(params: &[Var], max_value: f64) -> Result<()> {
    if max_value <= 0.0 {
        return Err(Error::InvalidConfig(
            "max_value must be positive in clip_grad_value".into(),
        ));
    }

    for p in params {
        if let Some(g) = p.grad() {
            let clipped = g.clamp(-max_value, max_value);
            set_grad(p, clipped)?;
        }
    }
    Ok(())
}

fn set_grad(param: &Var, new_grad: Tensor) -> Result<()> {
    param.zero_grad();
    let out = Var::from_custom_op(
        Tensor::scalar(0.0).on(new_grad.device())?,
        vec![param.clone()],
        move |_| Ok(vec![Some(new_grad.clone())]),
    );
    out.backward()
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::{Device, Tolerance};

    #[test]
    fn gradient_clipping_works() {
        let p = Var::param(
            Tensor::from_vec(vec![3.0, 4.0], &[2])
                .unwrap()
                .on(Device::Cpu)
                .unwrap(),
        );
        let loss = p.mul_scalar(0.5).mul(&p).unwrap().sum_all();
        loss.backward().unwrap();

        let orig_norm = clip_grad_norm(std::slice::from_ref(&p), 2.5).unwrap();
        assert!(Tolerance::F64_DEFAULT.is_close(orig_norm, 5.0));

        let g = p.grad().unwrap();
        let clipped_norm = g.as_slice().iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(Tolerance::F32_DEFAULT.is_close(clipped_norm, 2.5));

        clip_grad_value(std::slice::from_ref(&p), 1.0).unwrap();
        let g2 = p.grad().unwrap();
        assert!(g2.as_slice().iter().all(|&v| (-1.0..=1.0).contains(&v)));
    }
}
