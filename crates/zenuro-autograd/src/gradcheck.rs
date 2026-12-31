use crate::Var;
use zenuro_core::{Error, Result, Tolerance};
use zenuro_tensor::Tensor;

/// Verifies analytical backward gradients against central finite differences.
pub fn gradcheck<F>(inputs: &[&Var], f: F, eps: f64, tol: Tolerance) -> Result<()>
where
    F: Fn(&[&Var]) -> Result<Var>,
{
    for v in inputs {
        v.zero_grad();
    }

    let out = f(inputs)?;
    let loss = if out.numel() == 1 {
        out
    } else {
        let weights: Vec<f64> = (1..=out.numel()).map(|i| (i as f64) * 0.13 + 0.5).collect();
        let w = Var::from_tensor(Tensor::from_vec(weights, &out.shape())?.on(out.device())?);
        out.mul(&w)?.sum_all()
    };
    loss.backward()?;

    for (arg_idx, v) in inputs.iter().enumerate() {
        if !v.requires_grad() {
            continue;
        }
        let analytical = v.grad().ok_or_else(|| {
            Error::NumericalError(format!("missing analytical gradient for input {arg_idx}"))
        })?;

        let orig = v.data();
        let orig_slice = orig.as_slice();
        let mut numerical = vec![0.0; orig_slice.len()];

        for (i, slot) in numerical.iter_mut().enumerate() {
            let mut plus = orig_slice.to_vec();
            plus[i] += eps;
            let t_plus = Tensor::from_vec(plus, orig.shape())?.on(orig.device())?;
            v.set_data(t_plus)?;
            let l_plus = eval_scalar(&f, inputs)?;

            let mut minus = orig_slice.to_vec();
            minus[i] -= eps;
            let t_minus = Tensor::from_vec(minus, orig.shape())?.on(orig.device())?;
            v.set_data(t_minus)?;
            let l_minus = eval_scalar(&f, inputs)?;

            *slot = (l_plus - l_minus) / (2.0 * eps);
        }

        v.set_data(orig)?;

        for (elem_idx, (&a, &n)) in analytical
            .as_slice()
            .iter()
            .zip(numerical.iter())
            .enumerate()
        {
            if !tol.is_close(a, n) {
                return Err(Error::NumericalError(format!(
                    "gradcheck failed at input {arg_idx} elem {elem_idx}: analytical={a}, numerical={n}"
                )));
            }
        }
    }

    Ok(())
}

fn eval_scalar<F>(f: &F, inputs: &[&Var]) -> Result<f64>
where
    F: Fn(&[&Var]) -> Result<Var>,
{
    crate::no_grad(|| {
        let out = f(inputs)?;
        let scalar = if out.numel() == 1 {
            out
        } else {
            let weights: Vec<f64> = (1..=out.numel()).map(|i| (i as f64) * 0.13 + 0.5).collect();
            let w = Var::from_tensor(Tensor::from_vec(weights, &out.shape())?.on(out.device())?);
            out.mul(&w)?.sum_all()
        };
        scalar.item()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::Device;

    fn make_var(data: Vec<f64>, shape: &[usize]) -> Var {
        Var::new(
            Tensor::from_vec(data, shape)
                .unwrap()
                .on(Device::Cpu)
                .unwrap(),
            true,
        )
    }

    fn check_tol() -> Tolerance {
        Tolerance {
            atol: 1e-6,
            rtol: 1e-5,
        }
    }

    #[test]
    fn hand_derived_expression_graph() {
        // f(x, w, b) = ((x * w) + b)^2; df/dx = 2*(xw+b)*w, df/dw = 2*(xw+b)*x, df/db = 2*(xw+b)
        let x = make_var(vec![2.0], &[1]);
        let w = make_var(vec![-3.0], &[1]);
        let b = make_var(vec![1.0], &[1]);

        let y = x.mul(&w).unwrap().add(&b).unwrap();
        let z = y.mul(&y).unwrap();
        z.backward().unwrap();

        let tol = Tolerance::F64_DEFAULT;
        assert!(tol.is_close(x.grad().unwrap().item().unwrap(), 30.0));
        assert!(tol.is_close(w.grad().unwrap().item().unwrap(), -20.0));
        assert!(tol.is_close(b.grad().unwrap().item().unwrap(), -10.0));
    }

    #[test]
    fn gradient_accumulation_and_zero_grad() {
        let x = make_var(vec![3.0], &[1]);
        let y1 = x.mul(&x).unwrap();
        y1.backward().unwrap();
        assert_eq!(x.grad().unwrap().item().unwrap(), 6.0);

        let y2 = x.mul_scalar(4.0);
        y2.backward().unwrap();
        assert_eq!(x.grad().unwrap().item().unwrap(), 10.0);

        x.zero_grad();
        assert!(x.grad().is_none());
    }

    #[test]
    fn no_grad_and_detach() {
        let x = make_var(vec![2.0, 3.0], &[2]);
        let y = crate::no_grad(|| x.mul(&x).unwrap());
        assert!(!y.requires_grad());

        let z = x.detach().mul(&x).unwrap();
        let loss = z.sum_all();
        loss.backward().unwrap();
        assert_eq!(x.grad().unwrap().as_slice(), &[2.0, 3.0]);
    }

    #[test]
    fn gradcheck_binary_and_broadcasting() {
        let a = make_var(vec![1.2, -0.7, 2.3, 0.5, -1.1, 0.9], &[2, 3]);
        let b = make_var(vec![0.8, 1.5, -0.4], &[1, 3]);
        let tol = check_tol();

        gradcheck(&[&a, &b], |xs| xs[0].add(xs[1]), 1e-6, tol).unwrap();
        gradcheck(&[&a, &b], |xs| xs[0].sub(xs[1]), 1e-6, tol).unwrap();
        gradcheck(&[&a, &b], |xs| xs[0].mul(xs[1]), 1e-6, tol).unwrap();

        let b_pos = make_var(vec![1.2, 2.5, 1.7], &[3]);
        gradcheck(&[&a, &b_pos], |xs| xs[0].div(xs[1]), 1e-6, tol).unwrap();
    }

    #[test]
    fn gradcheck_matmul_all_variants() {
        let tol = check_tol();
        let a2 = make_var(vec![1.0, -2.0, 0.5, 3.0, -1.5, 2.0], &[2, 3]);
        let b2 = make_var(vec![0.7, 1.2, -0.8, 2.1, 1.5, -0.3], &[3, 2]);
        gradcheck(&[&a2, &b2], |xs| xs[0].matmul(xs[1]), 1e-6, tol).unwrap();

        let v1 = make_var(vec![1.1, -0.4, 2.2], &[3]);
        let v2 = make_var(vec![0.5, 1.8, -1.3], &[3]);
        gradcheck(&[&v1, &v2], |xs| xs[0].matmul(xs[1]), 1e-6, tol).unwrap();
        gradcheck(&[&v1, &b2], |xs| xs[0].matmul(xs[1]), 1e-6, tol).unwrap();
        gradcheck(&[&a2, &v1], |xs| xs[0].matmul(xs[1]), 1e-6, tol).unwrap();

        let ba = make_var(
            (0..12).map(|i| (i as f64) * 0.2 - 1.0).collect(),
            &[2, 1, 2, 3],
        );
        let bb = make_var(
            (0..18).map(|i| (i as f64) * 0.15 - 0.8).collect(),
            &[1, 3, 3, 2],
        );
        gradcheck(&[&ba, &bb], |xs| xs[0].matmul(xs[1]), 1e-6, tol).unwrap();
    }

    #[test]
    fn gradcheck_unary_activations_and_reductions() {
        let tol = check_tol();
        let pos = make_var(vec![0.5, 1.2, 2.1, 0.8, 1.5, 3.0], &[2, 3]);
        let signed = make_var(vec![-1.2, -0.4, 0.7, 1.8, -2.3, 0.9], &[2, 3]);

        gradcheck(&[&signed], |xs| Ok(xs[0].exp()), 1e-6, tol).unwrap();
        gradcheck(&[&pos], |xs| xs[0].log(), 1e-6, tol).unwrap();
        gradcheck(&[&pos], |xs| xs[0].sqrt(), 1e-6, tol).unwrap();
        gradcheck(&[&signed], |xs| Ok(xs[0].relu()), 1e-6, tol).unwrap();
        gradcheck(&[&signed], |xs| Ok(xs[0].sigmoid()), 1e-6, tol).unwrap();
        gradcheck(&[&signed], |xs| Ok(xs[0].tanh()), 1e-6, tol).unwrap();
        gradcheck(&[&signed], |xs| xs[0].softmax(1), 1e-6, tol).unwrap();
        gradcheck(&[&signed], |xs| xs[0].log_softmax(1), 1e-6, tol).unwrap();
        gradcheck(&[&signed], |xs| Ok(xs[0].sum_all()), 1e-6, tol).unwrap();
        gradcheck(&[&signed], |xs| xs[0].mean_all(), 1e-6, tol).unwrap();
        gradcheck(&[&signed], |xs| xs[0].sum(1, false), 1e-6, tol).unwrap();
        gradcheck(&[&signed], |xs| xs[0].mean(0, true), 1e-6, tol).unwrap();
        gradcheck(&[&signed], |xs| xs[0].reshape(&[3, 2]), 1e-6, tol).unwrap();
        gradcheck(&[&signed], |xs| xs[0].t(), 1e-6, tol).unwrap();
        gradcheck(
            &[&signed, &pos],
            |xs| Var::cat(&[xs[0], xs[1]], 0),
            1e-6,
            tol,
        )
        .unwrap();
        gradcheck(
            &[&signed, &pos],
            |xs| Var::stack(&[xs[0], xs[1]], 1),
            1e-6,
            tol,
        )
        .unwrap();
    }
}
