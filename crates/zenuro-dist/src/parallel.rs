use zenuro_autograd::Var;
use zenuro_core::{Device, Error, Result};
use zenuro_loss::mse_loss;
use zenuro_nn::Module;
use zenuro_optim::Optimizer;
use zenuro_tensor::Tensor;

#[derive(Debug, Clone)]
pub struct DataParallelStepReport {
    pub mean_loss: f64,
    pub num_workers: usize,
}

pub fn allreduce_average_grads(
    worker_grads: &[Vec<Option<Tensor>>],
    weights: &[f64],
) -> Result<Vec<Tensor>> {
    if worker_grads.is_empty() || weights.len() != worker_grads.len() {
        return Err(Error::InvalidConfig(
            "worker_grads and weights must be non-empty and match length".into(),
        ));
    }
    let num_params = worker_grads[0].len();
    let total_weight: f64 = weights.iter().sum();
    if total_weight <= 0.0 {
        return Err(Error::InvalidConfig(
            "total worker weight must be > 0".into(),
        ));
    }

    let mut averaged = Vec::with_capacity(num_params);
    for p_idx in 0..num_params {
        let first = worker_grads[0][p_idx]
            .as_ref()
            .ok_or_else(|| Error::InvalidConfig(format!("missing grad for param {p_idx}")))?;
        let mut acc = vec![0.0f64; first.numel()];
        let shape = first.shape().to_vec();
        let dev = first.device();

        for (w_idx, grads) in worker_grads.iter().enumerate() {
            let g = grads.get(p_idx).and_then(Option::as_ref).ok_or_else(|| {
                Error::InvalidConfig(format!("missing worker {w_idx} grad {p_idx}"))
            })?;
            if g.shape() != shape.as_slice() {
                return Err(Error::ShapeMismatch {
                    expected: shape,
                    got: g.shape().to_vec(),
                });
            }
            let scale = weights[w_idx] / total_weight;
            for (dst, &src) in acc.iter_mut().zip(g.as_slice()) {
                *dst += src * scale;
            }
        }
        averaged.push(Tensor::from_vec(acc, &shape)?.to_device(dev)?);
    }
    Ok(averaged)
}

pub struct DataParallelTrainer;

impl DataParallelTrainer {
    pub fn step_mse<M, F, O>(
        master: &mut M,
        optimizer: &mut O,
        make_replica: F,
        x: &Tensor,
        y: &Tensor,
        devices: &[Device],
    ) -> Result<DataParallelStepReport>
    where
        M: Module,
        F: Fn(Device) -> Result<M> + Sync,
        O: Optimizer,
    {
        let k = devices.len();
        if k == 0 {
            return Err(Error::InvalidConfig(
                "at least 1 worker device required".into(),
            ));
        }
        let n = x.shape()[0];
        if n < k {
            return Err(Error::InvalidConfig(
                "number of samples must be >= number of workers".into(),
            ));
        }

        let master_weights: Vec<Vec<f64>> = master
            .parameters()
            .iter()
            .map(|p| p.data().as_slice().to_vec())
            .collect();
        let master_shapes: Vec<Vec<usize>> = master.parameters().iter().map(Var::shape).collect();

        let shard_size = n / k;
        let rem = n % k;
        let mut shards = Vec::with_capacity(k);
        let mut offset = 0usize;
        for (i, &dev) in devices.iter().enumerate() {
            let count = shard_size + usize::from(i < rem);
            let xs = x.slice(0, offset, offset + count, 1)?.to_device(dev)?;
            let ys = y.slice(0, offset, offset + count, 1)?.to_device(dev)?;
            shards.push((dev, count as f64, xs, ys));
            offset += count;
        }

        let results: Vec<Result<(f64, Vec<Option<Tensor>>)>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(k);
            for (dev, _w, xs, ys) in &shards {
                let mw = &master_weights;
                let ms = &master_shapes;
                let maker = &make_replica;
                handles.push(s.spawn(move || -> Result<(f64, Vec<Option<Tensor>>)> {
                    let replica = maker(*dev)?;
                    for (idx, p) in replica.parameters().iter().enumerate() {
                        let t = Tensor::from_vec(mw[idx].clone(), &ms[idx])?.to_device(*dev)?;
                        p.set_data(t)?;
                        p.zero_grad();
                    }
                    let pred = replica.forward(&Var::from_tensor(xs.clone()))?;
                    let loss = mse_loss(&pred, &Var::from_tensor(ys.clone()))?;
                    let loss_val = loss.item()?;
                    loss.backward()?;
                    let grads: Vec<Option<Tensor>> = replica
                        .parameters()
                        .iter()
                        .map(|p| p.grad().map(|g| g.to_device(Device::Cpu)).transpose())
                        .collect::<Result<Vec<_>>>()?;
                    Ok((loss_val, grads))
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().map_err(|_| {
                        Error::InvalidConfig("data-parallel worker thread panicked".into())
                    })?
                })
                .collect()
        });

        let mut worker_grads = Vec::with_capacity(k);
        let mut weights = Vec::with_capacity(k);
        let mut weighted_loss = 0.0;
        let total_n = n as f64;
        for (idx, res) in results.into_iter().enumerate() {
            let (loss_val, grads) = res?;
            let w = shards[idx].1;
            weighted_loss += loss_val * (w / total_n);
            weights.push(w);
            worker_grads.push(grads);
        }

        let avg_grads = allreduce_average_grads(&worker_grads, &weights)?;
        let master_dev = master.parameters().first().map_or(Device::Cpu, Var::device);
        optimizer.zero_grad();
        for (p, g) in master.parameters().iter().zip(avg_grads) {
            let target_grad = g.to_device(master_dev)?;
            p.backward_with_grad(&target_grad)?;
        }
        optimizer.step()?;

        Ok(DataParallelStepReport {
            mean_loss: weighted_loss,
            num_workers: k,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::Tolerance;
    use zenuro_nn::{Linear, Sequential, Tanh};
    use zenuro_optim::SGD;

    fn make_net(dev: Device) -> Result<Sequential> {
        let mut m = Sequential::new()
            .add(Linear::with_seed(2, 4, 10)?)
            .add(Tanh)
            .add(Linear::with_seed(4, 1, 11)?);
        m.to(dev)?;
        Ok(m)
    }

    #[test]
    fn data_parallel_step_matches_single_device() {
        let x = Tensor::from_slice(&[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], &[4, 2])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();
        let y = Tensor::from_slice(&[0.0, 1.0, 1.0, 0.0], &[4, 1])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();

        let single = make_net(Device::Cpu).unwrap();
        let mut opt_single = SGD::new(single.parameters(), 0.1);
        opt_single.zero_grad();
        let pred_s = single.forward(&Var::from_tensor(x.clone())).unwrap();
        let loss_s = mse_loss(&pred_s, &Var::from_tensor(y.clone())).unwrap();
        let loss_s_val = loss_s.item().unwrap();
        loss_s.backward().unwrap();
        opt_single.step().unwrap();

        let mut dp = make_net(Device::Cpu).unwrap();
        let mut opt_dp = SGD::new(dp.parameters(), 0.1);
        let report = DataParallelTrainer::step_mse(
            &mut dp,
            &mut opt_dp,
            make_net,
            &x,
            &y,
            &[Device::Cpu, Device::Cpu],
        )
        .unwrap();

        assert!(Tolerance::F64_DEFAULT.is_close(loss_s_val, report.mean_loss));
        for (ps, pd) in single.parameters().iter().zip(dp.parameters().iter()) {
            for (&a, &b) in ps.data().as_slice().iter().zip(pd.data().as_slice()) {
                assert!(Tolerance::F64_DEFAULT.is_close(a, b));
            }
        }
    }
}
