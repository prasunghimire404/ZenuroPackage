use zenuro_autograd::Var;
use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

fn scalar_loss_var(val: f64, input: &Var, grad_base: Tensor) -> Result<Var> {
    let out = Tensor::scalar(val).on(input.device())?;
    let req = input.requires_grad();
    Ok(Var::from_custom_op(out, vec![input.clone()], move |g| {
        if !req {
            return Ok(vec![None]);
        }
        let scale = g.item()?;
        Ok(vec![Some(grad_base.mul_scalar(scale))])
    }))
}

fn check_matching_non_empty(pred: &Tensor, target: &Tensor) -> Result<usize> {
    if pred.shape() != target.shape() {
        return Err(Error::ShapeMismatch {
            expected: pred.shape().to_vec(),
            got: target.shape().to_vec(),
        });
    }
    let n = pred.numel();
    if n == 0 {
        return Err(Error::EmptyTensor);
    }
    Ok(n)
}

pub fn mse_loss(pred: &Var, target: &Var) -> Result<Var> {
    let diff = pred.sub(target)?;
    diff.mul(&diff)?.mean_all()
}

pub fn mae_loss(pred: &Var, target: &Var) -> Result<Var> {
    let p_data = pred.data();
    let t_data = target.data();
    let n = check_matching_non_empty(&p_data, &t_data)?;
    let diff = p_data.sub(&t_data)?;

    let val = diff.abs().mean_all()?;
    let grad_vals: Vec<f64> = diff
        .as_slice()
        .iter()
        .map(|&d| {
            if d > 0.0 {
                1.0 / (n as f64)
            } else if d < 0.0 {
                -1.0 / (n as f64)
            } else {
                0.0
            }
        })
        .collect();
    let grad_base = Tensor::from_vec(grad_vals, diff.shape())?.on(p_data.device())?;
    scalar_loss_var(val, pred, grad_base)
}

pub fn bce_loss(pred: &Var, target: &Var) -> Result<Var> {
    let p_data = pred.data();
    let t_data = target.data();
    let n = check_matching_non_empty(&p_data, &t_data)?;

    let eps = 1e-12;
    let mut sum = 0.0;
    let mut grad_vals = Vec::with_capacity(n);
    for (&p, &y) in p_data.as_slice().iter().zip(t_data.as_slice().iter()) {
        let pc = p.clamp(eps, 1.0 - eps);
        sum += -(y * pc.ln() + (1.0 - y) * (1.0 - pc).ln());
        grad_vals.push((pc - y) / (pc * (1.0 - pc) * (n as f64)));
    }

    let grad_base = Tensor::from_vec(grad_vals, p_data.shape())?.on(p_data.device())?;
    scalar_loss_var(sum / (n as f64), pred, grad_base)
}

/// Numerically stable binary cross-entropy from raw logits.
pub fn bce_with_logits_loss(logits: &Var, target: &Var) -> Result<Var> {
    let x_data = logits.data();
    let y_data = target.data();
    let n = check_matching_non_empty(&x_data, &y_data)?;

    let mut sum = 0.0;
    let mut grad_vals = Vec::with_capacity(n);
    for (&x, &y) in x_data.as_slice().iter().zip(y_data.as_slice().iter()) {
        let max_val = x.max(0.0);
        sum += max_val - x * y + ((-x.abs()).exp()).ln_1p();
        let sig = if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let e = x.exp();
            e / (1.0 + e)
        };
        grad_vals.push((sig - y) / (n as f64));
    }

    let grad_base = Tensor::from_vec(grad_vals, x_data.shape())?.on(x_data.device())?;
    scalar_loss_var(sum / (n as f64), logits, grad_base)
}

/// Numerically stable categorical cross-entropy over `[batch, classes]` logits and class indices.
pub fn cross_entropy_loss(logits: &Var, targets: &[usize]) -> Result<Var> {
    let shape = logits.shape();
    if shape.len() != 2 {
        return Err(Error::ShapeMismatch {
            expected: vec![targets.len(), 0],
            got: shape,
        });
    }
    let (batch, classes) = (shape[0], shape[1]);
    if batch != targets.len() {
        return Err(Error::ShapeMismatch {
            expected: vec![batch],
            got: vec![targets.len()],
        });
    }
    if batch == 0 || classes == 0 {
        return Err(Error::EmptyTensor);
    }

    for &t in targets {
        if t >= classes {
            return Err(Error::OutOfBounds {
                index: t,
                len: classes,
            });
        }
    }

    let log_probs = logits.log_softmax(1)?;
    let lp_data = log_probs.data();
    let mut one_hot = vec![0.0; batch * classes];
    for (row, &cls) in targets.iter().enumerate() {
        one_hot[row * classes + cls] = -1.0 / (batch as f64);
    }
    let mask =
        Var::from_tensor(Tensor::from_vec(one_hot, &[batch, classes])?.on(lp_data.device())?);
    Ok(log_probs.mul(&mask)?.sum_all())
}

pub fn huber_loss(pred: &Var, target: &Var, delta: f64) -> Result<Var> {
    if delta <= 0.0 {
        return Err(Error::InvalidConfig(
            "huber_loss delta must be positive".into(),
        ));
    }
    let p_data = pred.data();
    let t_data = target.data();
    let n = check_matching_non_empty(&p_data, &t_data)?;

    let mut sum = 0.0;
    let mut grad_vals = Vec::with_capacity(n);
    for (&p, &t) in p_data.as_slice().iter().zip(t_data.as_slice().iter()) {
        let diff = p - t;
        let abs_d = diff.abs();
        if abs_d <= delta {
            sum += 0.5 * diff * diff;
            grad_vals.push(diff / (n as f64));
        } else {
            sum += delta * (abs_d - 0.5 * delta);
            grad_vals.push((delta * diff.signum()) / (n as f64));
        }
    }

    let grad_base = Tensor::from_vec(grad_vals, p_data.shape())?.on(p_data.device())?;
    scalar_loss_var(sum / (n as f64), pred, grad_base)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_autograd::gradcheck;
    use zenuro_core::{Device, Tolerance};

    fn make_var(data: Vec<f64>, shape: &[usize], requires_grad: bool) -> Var {
        Var::new(
            Tensor::from_vec(data, shape)
                .unwrap()
                .on(Device::Cpu)
                .unwrap(),
            requires_grad,
        )
    }

    fn tol() -> Tolerance {
        Tolerance {
            atol: 1e-6,
            rtol: 1e-5,
        }
    }

    #[test]
    fn mse_and_mae_values_and_grads() {
        let pred = make_var(vec![2.0, -1.0, 4.0], &[3], true);
        let target = make_var(vec![1.0, 1.0, 2.0], &[3], false);

        let mse = mse_loss(&pred, &target).unwrap();
        assert!(Tolerance::F64_DEFAULT.is_close(mse.item().unwrap(), 3.0));
        gradcheck(&[&pred], |xs| mse_loss(xs[0], &target), 1e-6, tol()).unwrap();

        let mae = mae_loss(&pred, &target).unwrap();
        assert!(Tolerance::F64_DEFAULT.is_close(mae.item().unwrap(), 5.0 / 3.0));
        gradcheck(&[&pred], |xs| mae_loss(xs[0], &target), 1e-6, tol()).unwrap();
    }

    #[test]
    fn bce_and_bce_with_logits_gradcheck() {
        let probs = make_var(vec![0.2, 0.8, 0.6], &[3], true);
        let targets = make_var(vec![0.0, 1.0, 1.0], &[3], false);
        gradcheck(&[&probs], |xs| bce_loss(xs[0], &targets), 1e-6, tol()).unwrap();

        let logits = make_var(vec![-1.5, 2.0, 0.3], &[3], true);
        gradcheck(
            &[&logits],
            |xs| bce_with_logits_loss(xs[0], &targets),
            1e-6,
            tol(),
        )
        .unwrap();
    }

    #[test]
    fn cross_entropy_values_and_gradcheck() {
        let logits = make_var(vec![1.0, 2.0, 0.5, -0.5, 0.2, 1.5], &[2, 3], true);
        let targets = [1usize, 2];

        let ce = cross_entropy_loss(&logits, &targets).unwrap();
        assert!(ce.item().unwrap() > 0.0);
        gradcheck(
            &[&logits],
            |xs| cross_entropy_loss(xs[0], &targets),
            1e-6,
            tol(),
        )
        .unwrap();

        assert!(cross_entropy_loss(&logits, &[0, 5]).is_err());
    }

    #[test]
    fn huber_loss_values_and_gradcheck() {
        let pred = make_var(vec![0.5, 3.0, -2.5], &[3], true);
        let target = make_var(vec![0.0, 0.5, 0.0], &[3], false);

        let loss = huber_loss(&pred, &target, 1.0).unwrap();
        let expected = (0.125 + 2.0 + 2.0) / 3.0;
        assert!(Tolerance::F64_DEFAULT.is_close(loss.item().unwrap(), expected));
        gradcheck(&[&pred], |xs| huber_loss(xs[0], &target, 1.0), 1e-6, tol()).unwrap();
    }
}
