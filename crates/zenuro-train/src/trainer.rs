use crate::Loss;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use std::path::PathBuf;
use zenuro_autograd::{no_grad, Var};
use zenuro_core::{Error, Result};
use zenuro_io::{save_bundle, CheckpointMetadata};
use zenuro_nn::Module;
use zenuro_optim::{clip_grad_norm, clip_grad_value, Adam, AdamW, LrScheduler, Optimizer, SGD};
use zenuro_tensor::Tensor;

#[derive(Debug, Clone)]
pub struct EpochMetrics {
    pub epoch: usize,
    pub total_epochs: usize,
    pub train_loss: f64,
    pub val_loss: Option<f64>,
    pub lr: f64,
}

#[derive(Debug, Clone)]
pub struct TrainHistory {
    pub train_losses: Vec<f64>,
    pub val_losses: Vec<f64>,
    pub lrs: Vec<f64>,
    pub epochs_run: usize,
    pub best_epoch: Option<usize>,
    pub stopped_early: bool,
}

type EpochCallback<'a> = Box<dyn FnMut(&EpochMetrics) + 'a>;

pub struct Trainer<'a, M: Module, O: Optimizer> {
    model: &'a mut M,
    optimizer: O,
    loss: Loss,
    epochs: usize,
    batch_size: Option<usize>,
    seed: u64,
    shuffle: bool,
    patience: Option<usize>,
    min_delta: f64,
    restore_best: bool,
    log_every: Option<usize>,
    scheduler: Option<Box<dyn LrScheduler + 'a>>,
    clip_norm: Option<f64>,
    clip_value: Option<f64>,
    checkpoint_dir: Option<PathBuf>,
    checkpoint_every: Option<usize>,
    on_epoch_cb: Option<EpochCallback<'a>>,
}

impl<'a, M: Module> Trainer<'a, M, SGD> {
    pub fn sgd(model: &'a mut M, lr: f64, loss: Loss) -> Self {
        let params = model.parameters();
        Self::with_optimizer(model, SGD::new(params, lr), loss)
    }
}

impl<'a, M: Module> Trainer<'a, M, Adam> {
    pub fn adam(model: &'a mut M, lr: f64, loss: Loss) -> Self {
        let params = model.parameters();
        Self::with_optimizer(model, Adam::new(params, lr), loss)
    }
}

impl<'a, M: Module> Trainer<'a, M, AdamW> {
    pub fn adamw(model: &'a mut M, lr: f64, loss: Loss) -> Self {
        let params = model.parameters();
        Self::with_optimizer(model, AdamW::new(params, lr), loss)
    }
}

impl<'a, M: Module, O: Optimizer> Trainer<'a, M, O> {
    pub fn with_optimizer(model: &'a mut M, optimizer: O, loss: Loss) -> Self {
        Self {
            model,
            optimizer,
            loss,
            epochs: 100,
            batch_size: None,
            seed: 42,
            shuffle: true,
            patience: None,
            min_delta: 1e-6,
            restore_best: false,
            log_every: None,
            scheduler: None,
            clip_norm: None,
            clip_value: None,
            checkpoint_dir: None,
            checkpoint_every: None,
            on_epoch_cb: None,
        }
    }

    pub fn epochs(mut self, epochs: usize) -> Self {
        self.epochs = epochs;
        self
    }

    pub fn batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = Some(batch_size.max(1));
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn shuffle(mut self, shuffle: bool) -> Self {
        self.shuffle = shuffle;
        self
    }

    pub fn early_stopping(mut self, patience: usize, min_delta: f64) -> Self {
        self.patience = Some(patience.max(1));
        self.min_delta = min_delta;
        self.restore_best = true;
        self
    }

    pub fn restore_best_weights(mut self, restore: bool) -> Self {
        self.restore_best = restore;
        self
    }

    pub fn scheduler<S: LrScheduler + 'a>(mut self, scheduler: S) -> Self {
        self.scheduler = Some(Box::new(scheduler));
        self
    }

    pub fn clip_grad_norm(mut self, max_norm: f64) -> Self {
        self.clip_norm = Some(max_norm);
        self
    }

    pub fn clip_grad_value(mut self, max_value: f64) -> Self {
        self.clip_value = Some(max_value);
        self
    }

    pub fn checkpoint_dir(mut self, dir: impl Into<PathBuf>, every_epochs: Option<usize>) -> Self {
        self.checkpoint_dir = Some(dir.into());
        self.checkpoint_every = every_epochs.map(|e| e.max(1));
        self
    }

    pub fn on_epoch<F: FnMut(&EpochMetrics) + 'a>(mut self, callback: F) -> Self {
        self.on_epoch_cb = Some(Box::new(callback));
        self
    }

    pub fn log_every(mut self, interval: usize) -> Self {
        self.log_every = Some(interval.max(1));
        self
    }

    pub fn fit(&mut self, x: &Tensor, y: &Tensor) -> Result<TrainHistory> {
        self.fit_internal(x, y, None)
    }

    pub fn fit_with_val(
        &mut self,
        x_train: &Tensor,
        y_train: &Tensor,
        x_val: &Tensor,
        y_val: &Tensor,
    ) -> Result<TrainHistory> {
        self.fit_internal(x_train, y_train, Some((x_val, y_val)))
    }

    fn fit_internal(
        &mut self,
        x: &Tensor,
        y: &Tensor,
        val: Option<(&Tensor, &Tensor)>,
    ) -> Result<TrainHistory> {
        if x.ndim() == 0 || y.ndim() == 0 {
            return Err(Error::ShapeMismatch {
                expected: vec![1, 1],
                got: x.shape().to_vec(),
            });
        }
        let n_samples = x.shape()[0];
        if y.shape()[0] != n_samples {
            return Err(Error::ShapeMismatch {
                expected: vec![n_samples],
                got: vec![y.shape()[0]],
            });
        }
        if n_samples == 0 {
            return Err(Error::EmptyTensor);
        }

        let batch_size = self.batch_size.unwrap_or(n_samples).min(n_samples);
        let mut rng = StdRng::seed_from_u64(self.seed);
        let mut indices: Vec<usize> = (0..n_samples).collect();

        let mut train_losses = Vec::with_capacity(self.epochs);
        let mut val_losses = Vec::new();
        let mut lrs = Vec::with_capacity(self.epochs);
        let mut best_loss = f64::INFINITY;
        let mut best_epoch = None;
        let mut best_weights: Option<Vec<Tensor>> = None;
        let mut stale_epochs = 0usize;
        let mut stopped_early = false;

        for epoch in 0..self.epochs {
            self.model.train();
            if self.shuffle && batch_size < n_samples {
                indices.shuffle(&mut rng);
            }

            let mut epoch_loss_sum = 0.0;
            let mut batch_count = 0usize;

            for chunk in indices.chunks(batch_size) {
                let (xb, yb) = if chunk.len() == n_samples && !self.shuffle {
                    (x.clone(), y.clone())
                } else {
                    (x.index_select(0, chunk)?, y.index_select(0, chunk)?)
                };

                self.optimizer.zero_grad();
                let pred = self.model.forward(&Var::from_tensor(xb))?;
                let loss = self.loss.compute_tensor(&pred, &yb)?;
                let loss_val = loss.item()?;
                loss.backward()?;

                if let Some(max_norm) = self.clip_norm {
                    let params = self.model.parameters();
                    clip_grad_norm(&params, max_norm)?;
                }
                if let Some(max_val) = self.clip_value {
                    let params = self.model.parameters();
                    clip_grad_value(&params, max_val)?;
                }

                self.optimizer.step()?;

                epoch_loss_sum += loss_val;
                batch_count += 1;
            }

            let train_loss = epoch_loss_sum / (batch_count as f64);
            train_losses.push(train_loss);

            let monitored = if let Some((xv, yv)) = val {
                let vl = self.evaluate(xv, yv)?;
                val_losses.push(vl);
                vl
            } else {
                train_loss
            };

            let current_lr = if let Some(sched) = &mut self.scheduler {
                sched.step(&mut self.optimizer)
            } else {
                self.optimizer.lr()
            };
            lrs.push(current_lr);

            if let Some(cb) = &mut self.on_epoch_cb {
                cb(&EpochMetrics {
                    epoch: epoch + 1,
                    total_epochs: self.epochs,
                    train_loss,
                    val_loss: val_losses.last().copied(),
                    lr: current_lr,
                });
            }

            if let Some(interval) = self.log_every {
                if (epoch + 1) % interval == 0 || epoch + 1 == self.epochs {
                    tracing::info!(
                        epoch = epoch + 1,
                        total_epochs = self.epochs,
                        train_loss = train_loss,
                        val_loss = ?val_losses.last().copied(),
                        lr = current_lr,
                        "train_epoch"
                    );
                }
            }

            if let Some(dir) = &self.checkpoint_dir {
                if let Some(every) = self.checkpoint_every {
                    if (epoch + 1) % every == 0 {
                        let meta = CheckpointMetadata::new(
                            "trained_module",
                            self.seed,
                            serde_json::json!({ "epoch": epoch + 1, "train_loss": train_loss }),
                        );
                        save_bundle(dir.join(format!("epoch_{}", epoch + 1)), self.model, &meta)
                            .map_err(Error::from)?;
                    }
                }
            }

            if best_loss - monitored > self.min_delta {
                best_loss = monitored;
                best_epoch = Some(epoch + 1);
                stale_epochs = 0;
                if self.restore_best {
                    best_weights = Some(self.model.parameters().iter().map(Var::data).collect());
                }
                if let Some(dir) = &self.checkpoint_dir {
                    let meta = CheckpointMetadata::new(
                        "trained_module",
                        self.seed,
                        serde_json::json!({ "best_epoch": epoch + 1, "best_loss": best_loss }),
                    );
                    save_bundle(dir.join("best"), self.model, &meta).map_err(Error::from)?;
                }
            } else if let Some(patience) = self.patience {
                stale_epochs += 1;
                if stale_epochs >= patience {
                    stopped_early = true;
                    break;
                }
            }
        }

        if self.restore_best {
            if let Some(weights) = best_weights {
                for (p, best_t) in self.model.parameters().iter().zip(weights) {
                    p.set_data(best_t)?;
                }
            }
        }

        self.model.eval();

        Ok(TrainHistory {
            epochs_run: train_losses.len(),
            train_losses,
            val_losses,
            lrs,
            best_epoch,
            stopped_early,
        })
    }

    pub fn evaluate(&mut self, x: &Tensor, y: &Tensor) -> Result<f64> {
        self.model.eval();
        no_grad(|| {
            let pred = self.model.forward(&Var::from_tensor(x.clone()))?;
            let loss = self.loss.compute_tensor(&pred, y)?;
            loss.item()
        })
    }

    pub fn predict(&mut self, x: &Tensor) -> Result<Tensor> {
        self.model.eval();
        no_grad(|| Ok(self.model.forward(&Var::from_tensor(x.clone()))?.data()))
    }
}

pub fn predict<M: Module>(model: &mut M, x: &Tensor) -> Result<Tensor> {
    model.eval();
    no_grad(|| Ok(model.forward(&Var::from_tensor(x.clone()))?.data()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::{Device, Tolerance};
    use zenuro_nn::{Linear, ReLU, Sequential, Sigmoid, Tanh};

    #[test]
    fn xor_training_converges() {
        let x = Tensor::from_vec(vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], &[4, 2])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();
        let y = Tensor::from_vec(vec![0.0, 1.0, 1.0, 0.0], &[4, 1])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();

        let mut model = Sequential::new()
            .add(Linear::with_seed(2, 8, 101).unwrap())
            .add(Tanh)
            .add(Linear::with_seed(8, 1, 102).unwrap())
            .add(Sigmoid);
        model.to(Device::Cpu).unwrap();

        let history = Trainer::adam(&mut model, 0.05, Loss::Mse)
            .epochs(400)
            .seed(42)
            .fit(&x, &y)
            .unwrap();

        let final_loss = *history.train_losses.last().unwrap();
        assert!(final_loss < 1e-3, "XOR final loss too high: {final_loss}");

        let preds = predict(&mut model, &x).unwrap();
        let expected = [0.0, 1.0, 1.0, 0.0];
        for (p, e) in preds.as_slice().iter().zip(expected.iter()) {
            assert!((p - e).abs() < 0.05, "pred={p}, expected={e}");
        }
    }

    #[test]
    fn linear_regression_recovers_weights() {
        let mut x_vals = Vec::new();
        let mut y_vals = Vec::new();
        for i in 0..40 {
            let x0 = ((i as f64) - 20.0) * 0.1;
            let x1 = (((i * 7) % 13) as f64 - 6.0) * 0.15;
            x_vals.push(x0);
            x_vals.push(x1);
            y_vals.push(3.0 * x0 - 2.0 * x1 + 0.5);
        }
        let x = Tensor::from_vec(x_vals, &[40, 2])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();
        let y = Tensor::from_vec(y_vals, &[40, 1])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();

        let mut layer = Linear::with_seed(2, 1, 7).unwrap();
        layer.to(Device::Cpu).unwrap();

        let history = Trainer::adam(&mut layer, 0.1, Loss::Mse)
            .epochs(300)
            .batch_size(16)
            .seed(11)
            .fit(&x, &y)
            .unwrap();

        assert!(*history.train_losses.last().unwrap() < 1e-6);

        let w = layer.weight.data();
        let b = layer.bias.as_ref().unwrap().data();
        let tol = Tolerance {
            atol: 1e-2,
            rtol: 1e-2,
        };
        assert!(tol.is_close(w.as_slice()[0], 3.0));
        assert!(tol.is_close(w.as_slice()[1], -2.0));
        assert!(tol.is_close(b.as_slice()[0], 0.5));
    }

    #[test]
    fn logistic_regression_binary_classification() {
        let mut x_vals = Vec::new();
        let mut y_vals = Vec::new();
        for i in 0..40 {
            let x0 = ((i as f64) - 20.0) * 0.2;
            let x1 = if i < 20 { -1.0 } else { 1.0 };
            x_vals.push(x0);
            x_vals.push(x1);
            y_vals.push(if x0 + x1 > 0.0 { 1.0 } else { 0.0 });
        }
        let x = Tensor::from_vec(x_vals, &[40, 2])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();
        let y = Tensor::from_vec(y_vals, &[40, 1])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();

        let mut model = Sequential::new().add(Linear::with_seed(2, 1, 5).unwrap());
        model.to(Device::Cpu).unwrap();

        let history = Trainer::adam(&mut model, 0.1, Loss::BceWithLogits)
            .epochs(200)
            .fit(&x, &y)
            .unwrap();
        assert!(*history.train_losses.last().unwrap() < 0.15);

        let logits = predict(&mut model, &x).unwrap();
        let correct = logits
            .as_slice()
            .iter()
            .zip(y.as_slice().iter())
            .filter(|(&l, &t)| ((l >= 0.0) as i32 as f64 - t).abs() < 1e-6)
            .count();
        assert!(correct >= 38, "accuracy too low: {correct}/40");
    }

    #[test]
    fn mlp_multiclass_with_validation_and_early_stopping() {
        let mut x_train = Vec::new();
        let mut y_train = Vec::new();
        for cls in 0..3 {
            let cx = match cls {
                0 => -2.0,
                1 => 2.0,
                _ => 0.0,
            };
            let cy = match cls {
                0 => -1.5,
                1 => -1.5,
                _ => 2.0,
            };
            for j in 0..10 {
                x_train.push(cx + ((j as f64) - 4.5) * 0.08);
                x_train.push(cy + (((j * 3) % 5) as f64 - 2.0) * 0.08);
                y_train.push(cls as f64);
            }
        }
        let x = Tensor::from_vec(x_train, &[30, 2])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();
        let y = Tensor::from_vec(y_train, &[30, 1])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();

        let mut model = Sequential::new()
            .add(Linear::with_seed(2, 12, 21).unwrap())
            .add(ReLU)
            .add(Linear::with_seed(12, 3, 22).unwrap());
        model.to(Device::Cpu).unwrap();

        let history = Trainer::adam(&mut model, 0.05, Loss::CrossEntropy)
            .epochs(200)
            .early_stopping(20, 1e-4)
            .fit_with_val(&x, &y, &x, &y)
            .unwrap();

        assert!(*history.val_losses.last().unwrap() < 0.05);

        let preds = predict(&mut model, &x).unwrap().argmax(1, false).unwrap();
        let correct = preds
            .as_slice()
            .iter()
            .zip(y.as_slice().iter())
            .filter(|(&p, &t)| (p - t).abs() < 1e-6)
            .count();
        assert_eq!(correct, 30);
    }

    #[test]
    fn same_seed_is_reproducible() {
        let x = Tensor::rand(&[16, 3], Some(1)).on(Device::Cpu).unwrap();
        let y = Tensor::rand(&[16, 1], Some(2)).on(Device::Cpu).unwrap();

        let run = || {
            let mut m = Sequential::new()
                .add(Linear::with_seed(3, 6, 99).unwrap())
                .add(Tanh)
                .add(Linear::with_seed(6, 1, 100).unwrap());
            m.to(Device::Cpu).unwrap();
            let h = Trainer::adam(&mut m, 0.02, Loss::Mse)
                .epochs(30)
                .batch_size(4)
                .seed(777)
                .fit(&x, &y)
                .unwrap();
            h
        };

        let h1 = run();
        let h2 = run();
        assert_eq!(h1.train_losses, h2.train_losses);
    }

    #[test]
    fn scheduler_clip_callback_checkpoint_and_gpu_training_work() {
        let x = Tensor::from_slice(&[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], &[4, 2])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();
        let y = Tensor::from_slice(&[0.0, 1.0, 1.0, 0.0], &[4, 1])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();

        let ckpt_root = std::env::temp_dir().join("zenuro_train_ckpt_cb_test");
        let _ = std::fs::remove_dir_all(&ckpt_root);
        let mut seen_epochs = 0usize;

        let mut model = Sequential::new()
            .add(Linear::with_seed(2, 8, 101).unwrap())
            .add(Tanh)
            .add(Linear::with_seed(8, 1, 102).unwrap())
            .add(Sigmoid);
        model.to(Device::Cpu).unwrap();

        let history = Trainer::adam(&mut model, 0.08, Loss::Mse)
            .epochs(40)
            .scheduler(zenuro_optim::StepLR::new(0.08, 10, 0.5))
            .clip_grad_norm(1.0)
            .early_stopping(35, 1e-7)
            .checkpoint_dir(&ckpt_root, Some(20))
            .log_every(20)
            .on_epoch(|_| {
                seen_epochs += 1;
            })
            .fit(&x, &y)
            .unwrap();

        assert_eq!(seen_epochs, history.epochs_run);
        assert!(history.best_epoch.is_some());
        assert!(history.lrs.last().unwrap() < history.lrs.first().unwrap());
        assert!(ckpt_root.join("best").join("model.safetensors").exists());
        assert!(ckpt_root
            .join("epoch_20")
            .join("model.safetensors")
            .exists());
        let _ = std::fs::remove_dir_all(&ckpt_root);

        // Real GPU-resident MLP training step when a hardware adapter is present
        match x.to_device(Device::gpu(0)) {
            Ok(x_gpu) => {
                let y_gpu = y.to_device(Device::gpu(0)).unwrap();
                let mut gpu_model = Sequential::new()
                    .add(Linear::with_seed(2, 4, 1).unwrap())
                    .add(ReLU)
                    .add(Linear::with_seed(4, 1, 2).unwrap());
                gpu_model.to(Device::gpu(0)).unwrap();
                let h_gpu = Trainer::adam(&mut gpu_model, 0.05, Loss::Mse)
                    .epochs(15)
                    .fit(&x_gpu, &y_gpu)
                    .unwrap();
                assert!(h_gpu.train_losses.last().unwrap() < h_gpu.train_losses.first().unwrap());
            }
            Err(err) => {
                eprintln!("[SKIP] GPU training branch in zenuro-train test: {err}");
            }
        }
    }
}
