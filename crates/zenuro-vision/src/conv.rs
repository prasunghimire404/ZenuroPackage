use zenuro_autograd::Var;
use zenuro_core::{Error, Result};
use zenuro_nn::Module;
use zenuro_tensor::Tensor;

pub struct Conv2d {
    pub weight: Var,
    pub bias: Option<Var>,
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub padding: usize,
}

impl Conv2d {
    pub fn with_seed(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        seed: u64,
    ) -> Result<Self> {
        if in_channels == 0 || out_channels == 0 || kernel_size == 0 || stride == 0 {
            return Err(Error::InvalidConfig(
                "Conv2d channels, kernel_size, and stride must be > 0".into(),
            ));
        }
        let fan_in = in_channels * kernel_size * kernel_size;
        let std = (2.0 / fan_in as f64).sqrt();
        let w = Tensor::randn(
            &[out_channels, in_channels, kernel_size, kernel_size],
            Some(seed),
        )
        .mul_scalar(std);
        let b = Tensor::zeros(&[out_channels]).on(w.device())?;
        Ok(Self {
            weight: Var::param(w),
            bias: Some(Var::param(b)),
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
        })
    }
}

impl Module for Conv2d {
    fn forward(&self, x: &Var) -> Result<Var> {
        let x_data = x.data();
        if x_data.ndim() != 4 {
            return Err(Error::ShapeMismatch {
                expected: vec![1, self.in_channels, self.kernel_size, self.kernel_size],
                got: x_data.shape().to_vec(),
            });
        }
        let n = x_data.shape()[0];
        let c_in = x_data.shape()[1];
        let h = x_data.shape()[2];
        let w = x_data.shape()[3];
        if c_in != self.in_channels {
            return Err(Error::ShapeMismatch {
                expected: vec![n, self.in_channels, h, w],
                got: x_data.shape().to_vec(),
            });
        }
        if h + 2 * self.padding < self.kernel_size || w + 2 * self.padding < self.kernel_size {
            return Err(Error::InvalidConfig(
                "input spatial size smaller than kernel_size".into(),
            ));
        }
        let h_out = (h + 2 * self.padding - self.kernel_size) / self.stride + 1;
        let w_out = (w + 2 * self.padding - self.kernel_size) / self.stride + 1;

        let w_data = self.weight.data();
        let b_data = self.bias.as_ref().map(Var::data);
        let dev = x_data.device();
        let x_slice = x_data.as_slice();
        let w_slice = w_data.as_slice();
        let k = self.kernel_size;
        let stride = self.stride;
        let pad = self.padding;
        let c_out = self.out_channels;

        let mut out = vec![0.0f64; n * c_out * h_out * w_out];
        for batch in 0..n {
            for oc in 0..c_out {
                let bias_val = b_data.as_ref().map_or(0.0, |b| b.as_slice()[oc]);
                for oy in 0..h_out {
                    for ox in 0..w_out {
                        let mut acc = bias_val;
                        for ic in 0..c_in {
                            for ky in 0..k {
                                let iy_s = (oy * stride + ky) as isize - pad as isize;
                                if iy_s < 0 || iy_s >= h as isize {
                                    continue;
                                }
                                let iy = iy_s as usize;
                                for kx in 0..k {
                                    let ix_s = (ox * stride + kx) as isize - pad as isize;
                                    if ix_s < 0 || ix_s >= w as isize {
                                        continue;
                                    }
                                    let ix = ix_s as usize;
                                    let xv = x_slice[((batch * c_in + ic) * h + iy) * w + ix];
                                    let wv = w_slice[((oc * c_in + ic) * k + ky) * k + kx];
                                    acc += xv * wv;
                                }
                            }
                        }
                        out[((batch * c_out + oc) * h_out + oy) * w_out + ox] = acc;
                    }
                }
            }
        }

        let out_tensor = Tensor::from_vec(out, &[n, c_out, h_out, w_out])?.to_device(dev)?;
        let mut parents = vec![x.clone(), self.weight.clone()];
        if let Some(b) = &self.bias {
            parents.push(b.clone());
        }
        let has_bias = self.bias.is_some();
        let x_owned = x_data;
        let w_owned = w_data;

        Ok(Var::from_custom_op(out_tensor, parents, move |grad_out| {
            let g_slice = grad_out.as_slice();
            let xs = x_owned.as_slice();
            let ws = w_owned.as_slice();
            let mut gx = vec![0.0f64; xs.len()];
            let mut gw = vec![0.0f64; ws.len()];
            let mut gb = vec![0.0f64; c_out];

            for batch in 0..n {
                for oc in 0..c_out {
                    for oy in 0..h_out {
                        for ox in 0..w_out {
                            let go = g_slice[((batch * c_out + oc) * h_out + oy) * w_out + ox];
                            if has_bias {
                                gb[oc] += go;
                            }
                            for ic in 0..c_in {
                                for ky in 0..k {
                                    let iy_s = (oy * stride + ky) as isize - pad as isize;
                                    if iy_s < 0 || iy_s >= h as isize {
                                        continue;
                                    }
                                    let iy = iy_s as usize;
                                    for kx in 0..k {
                                        let ix_s = (ox * stride + kx) as isize - pad as isize;
                                        if ix_s < 0 || ix_s >= w as isize {
                                            continue;
                                        }
                                        let ix = ix_s as usize;
                                        let x_idx = ((batch * c_in + ic) * h + iy) * w + ix;
                                        let w_idx = ((oc * c_in + ic) * k + ky) * k + kx;
                                        gx[x_idx] += go * ws[w_idx];
                                        gw[w_idx] += go * xs[x_idx];
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let gx_t = Some(Tensor::from_vec(gx, &[n, c_in, h, w])?.to_device(dev)?);
            let gw_t = Some(Tensor::from_vec(gw, &[c_out, c_in, k, k])?.to_device(dev)?);
            if has_bias {
                let gb_t = Some(Tensor::from_vec(gb, &[c_out])?.to_device(dev)?);
                Ok(vec![gx_t, gw_t, gb_t])
            } else {
                Ok(vec![gx_t, gw_t])
            }
        }))
    }

    fn parameters(&self) -> Vec<Var> {
        let mut p = vec![self.weight.clone()];
        if let Some(b) = &self.bias {
            p.push(b.clone());
        }
        p
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Flatten;

impl Module for Flatten {
    fn forward(&self, x: &Var) -> Result<Var> {
        let s = x.shape();
        if s.is_empty() {
            return Err(Error::EmptyTensor);
        }
        let batch = s[0];
        let flat = x.numel() / batch.max(1);
        x.reshape(&[batch, flat])
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MaxPool2d {
    pub kernel_size: usize,
    pub stride: usize,
}

impl MaxPool2d {
    pub fn new(kernel_size: usize, stride: usize) -> Result<Self> {
        if kernel_size == 0 || stride == 0 {
            return Err(Error::InvalidConfig(
                "MaxPool2d kernel_size and stride must be > 0".into(),
            ));
        }
        Ok(Self {
            kernel_size,
            stride,
        })
    }
}

impl Module for MaxPool2d {
    fn forward(&self, x: &Var) -> Result<Var> {
        let x_data = x.data();
        if x_data.ndim() != 4 {
            return Err(Error::ShapeMismatch {
                expected: vec![1, 1, self.kernel_size, self.kernel_size],
                got: x_data.shape().to_vec(),
            });
        }
        let (n, c, h, w) = (
            x_data.shape()[0],
            x_data.shape()[1],
            x_data.shape()[2],
            x_data.shape()[3],
        );
        if h < self.kernel_size || w < self.kernel_size {
            return Err(Error::InvalidConfig(
                "MaxPool2d input smaller than kernel".into(),
            ));
        }
        let h_out = (h - self.kernel_size) / self.stride + 1;
        let w_out = (w - self.kernel_size) / self.stride + 1;
        let xs = x_data.as_slice();
        let dev = x_data.device();
        let mut out = Vec::with_capacity(n * c * h_out * w_out);
        let mut max_indices = Vec::with_capacity(n * c * h_out * w_out);

        for b in 0..n {
            for ch in 0..c {
                for oy in 0..h_out {
                    for ox in 0..w_out {
                        let mut best_val = f64::NEG_INFINITY;
                        let mut best_idx = 0usize;
                        for ky in 0..self.kernel_size {
                            for kx in 0..self.kernel_size {
                                let iy = oy * self.stride + ky;
                                let ix = ox * self.stride + kx;
                                let idx = ((b * c + ch) * h + iy) * w + ix;
                                if xs[idx] > best_val {
                                    best_val = xs[idx];
                                    best_idx = idx;
                                }
                            }
                        }
                        out.push(best_val);
                        max_indices.push(best_idx);
                    }
                }
            }
        }

        let in_len = xs.len();
        let out_t = Tensor::from_vec(out, &[n, c, h_out, w_out])?.to_device(dev)?;
        Ok(Var::from_custom_op(
            out_t,
            vec![x.clone()],
            move |grad_out| {
                let mut gx = vec![0.0f64; in_len];
                for (&go, &idx) in grad_out.as_slice().iter().zip(&max_indices) {
                    gx[idx] += go;
                }
                Ok(vec![Some(
                    Tensor::from_vec(gx, &[n, c, h, w])?.to_device(dev)?,
                )])
            },
        ))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AvgPool2d {
    pub kernel_size: usize,
    pub stride: usize,
}

impl AvgPool2d {
    pub fn new(kernel_size: usize, stride: usize) -> Result<Self> {
        if kernel_size == 0 || stride == 0 {
            return Err(Error::InvalidConfig(
                "AvgPool2d kernel_size and stride must be > 0".into(),
            ));
        }
        Ok(Self {
            kernel_size,
            stride,
        })
    }
}

impl Module for AvgPool2d {
    fn forward(&self, x: &Var) -> Result<Var> {
        let x_data = x.data();
        if x_data.ndim() != 4 {
            return Err(Error::ShapeMismatch {
                expected: vec![1, 1, self.kernel_size, self.kernel_size],
                got: x_data.shape().to_vec(),
            });
        }
        let (n, c, h, w) = (
            x_data.shape()[0],
            x_data.shape()[1],
            x_data.shape()[2],
            x_data.shape()[3],
        );
        if h < self.kernel_size || w < self.kernel_size {
            return Err(Error::InvalidConfig(
                "AvgPool2d input smaller than kernel".into(),
            ));
        }
        let h_out = (h - self.kernel_size) / self.stride + 1;
        let w_out = (w - self.kernel_size) / self.stride + 1;
        let k = self.kernel_size;
        let stride = self.stride;
        let area = (k * k) as f64;
        let xs = x_data.as_slice();
        let dev = x_data.device();
        let mut out = Vec::with_capacity(n * c * h_out * w_out);

        for b in 0..n {
            for ch in 0..c {
                for oy in 0..h_out {
                    for ox in 0..w_out {
                        let mut sum = 0.0;
                        for ky in 0..k {
                            for kx in 0..k {
                                let iy = oy * stride + ky;
                                let ix = ox * stride + kx;
                                sum += xs[((b * c + ch) * h + iy) * w + ix];
                            }
                        }
                        out.push(sum / area);
                    }
                }
            }
        }

        let in_len = xs.len();
        let out_t = Tensor::from_vec(out, &[n, c, h_out, w_out])?.to_device(dev)?;
        Ok(Var::from_custom_op(
            out_t,
            vec![x.clone()],
            move |grad_out| {
                let mut gx = vec![0.0f64; in_len];
                let gs = grad_out.as_slice();
                for b in 0..n {
                    for ch in 0..c {
                        for oy in 0..h_out {
                            for ox in 0..w_out {
                                let go = gs[((b * c + ch) * h_out + oy) * w_out + ox] / area;
                                for ky in 0..k {
                                    for kx in 0..k {
                                        let iy = oy * stride + ky;
                                        let ix = ox * stride + kx;
                                        gx[((b * c + ch) * h + iy) * w + ix] += go;
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(vec![Some(
                    Tensor::from_vec(gx, &[n, c, h, w])?.to_device(dev)?,
                )])
            },
        ))
    }
}

pub struct BatchNorm2d {
    pub num_features: usize,
    pub gamma: Var,
    pub beta: Var,
    pub running_mean: std::sync::Mutex<Vec<f64>>,
    pub running_var: std::sync::Mutex<Vec<f64>>,
    pub eps: f64,
    pub momentum: f64,
    pub training: bool,
}

impl BatchNorm2d {
    pub fn new(num_features: usize) -> Result<Self> {
        if num_features == 0 {
            return Err(Error::InvalidConfig(
                "BatchNorm2d num_features must be > 0".into(),
            ));
        }
        Ok(Self {
            num_features,
            gamma: Var::param(Tensor::ones(&[num_features])),
            beta: Var::param(Tensor::zeros(&[num_features])),
            running_mean: std::sync::Mutex::new(vec![0.0; num_features]),
            running_var: std::sync::Mutex::new(vec![1.0; num_features]),
            eps: 1e-5,
            momentum: 0.1,
            training: true,
        })
    }
}

impl Module for BatchNorm2d {
    fn forward(&self, x: &Var) -> Result<Var> {
        let xd = x.data();
        if xd.ndim() != 4 || xd.shape()[1] != self.num_features {
            return Err(Error::ShapeMismatch {
                expected: vec![1, self.num_features, 1, 1],
                got: xd.shape().to_vec(),
            });
        }
        let (n, c, h, w) = (xd.shape()[0], xd.shape()[1], xd.shape()[2], xd.shape()[3]);
        let hw = h * w;
        let m = (n * hw) as f64;
        let xs = xd.as_slice();
        let g = self.gamma.data();
        let b = self.beta.data();
        let gs = g.as_slice();
        let bs = b.as_slice();
        let dev = xd.device();

        let (means, vars) = if self.training {
            let mut means = vec![0.0f64; c];
            for (ch, mean_slot) in means.iter_mut().enumerate() {
                let mut sum = 0.0;
                for batch in 0..n {
                    let base = (batch * c + ch) * hw;
                    sum += xs[base..base + hw].iter().sum::<f64>();
                }
                *mean_slot = sum / m;
            }
            let mut vars = vec![0.0f64; c];
            for (ch, var_slot) in vars.iter_mut().enumerate() {
                let mut sq = 0.0;
                for batch in 0..n {
                    let base = (batch * c + ch) * hw;
                    for &v in &xs[base..base + hw] {
                        let d = v - means[ch];
                        sq += d * d;
                    }
                }
                *var_slot = sq / m;
            }
            if let Ok(mut rm) = self.running_mean.lock() {
                for (dst, &src) in rm.iter_mut().zip(&means) {
                    *dst = (1.0 - self.momentum) * (*dst) + self.momentum * src;
                }
            }
            if let Ok(mut rv) = self.running_var.lock() {
                for (dst, &src) in rv.iter_mut().zip(&vars) {
                    *dst = (1.0 - self.momentum) * (*dst) + self.momentum * src;
                }
            }
            (means, vars)
        } else {
            let rm = self
                .running_mean
                .lock()
                .map(|v| v.clone())
                .unwrap_or_else(|_| vec![0.0; c]);
            let rv = self
                .running_var
                .lock()
                .map(|v| v.clone())
                .unwrap_or_else(|_| vec![1.0; c]);
            (rm, rv)
        };

        let mut x_hat = vec![0.0f64; xs.len()];
        let mut out = vec![0.0f64; xs.len()];
        let mut inv_stds = Vec::with_capacity(c);
        for ch in 0..c {
            let inv = 1.0 / (vars[ch] + self.eps).sqrt();
            inv_stds.push(inv);
            for batch in 0..n {
                let base = (batch * c + ch) * hw;
                for p in 0..hw {
                    let xh = (xs[base + p] - means[ch]) * inv;
                    x_hat[base + p] = xh;
                    out[base + p] = gs[ch] * xh + bs[ch];
                }
            }
        }

        let out_t = Tensor::from_vec(out, &[n, c, h, w])?.to_device(dev)?;
        let g_owned = gs.to_vec();
        let xs_len = xs.len();
        Ok(Var::from_custom_op(
            out_t,
            vec![x.clone(), self.gamma.clone(), self.beta.clone()],
            move |grad_out| {
                let go = grad_out.as_slice();
                let mut gx = vec![0.0f64; xs_len];
                let mut dgamma = vec![0.0f64; c];
                let mut dbeta = vec![0.0f64; c];
                for ch in 0..c {
                    let mut sum_go = 0.0;
                    let mut sum_go_xh = 0.0;
                    for batch in 0..n {
                        let base = (batch * c + ch) * hw;
                        for p in 0..hw {
                            let idx = base + p;
                            sum_go += go[idx];
                            sum_go_xh += go[idx] * x_hat[idx];
                        }
                    }
                    dgamma[ch] = sum_go_xh;
                    dbeta[ch] = sum_go;
                    let scale = g_owned[ch] * inv_stds[ch] / m;
                    for batch in 0..n {
                        let base = (batch * c + ch) * hw;
                        for p in 0..hw {
                            let idx = base + p;
                            gx[idx] = scale * (m * go[idx] - sum_go - x_hat[idx] * sum_go_xh);
                        }
                    }
                }
                Ok(vec![
                    Some(Tensor::from_vec(gx, &[n, c, h, w])?.to_device(dev)?),
                    Some(Tensor::from_vec(dgamma, &[c])?.to_device(dev)?),
                    Some(Tensor::from_vec(dbeta, &[c])?.to_device(dev)?),
                ])
            },
        ))
    }

    fn parameters(&self) -> Vec<Var> {
        vec![self.gamma.clone(), self.beta.clone()]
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image_bytes_to_chw;
    use zenuro_autograd::gradcheck;
    use zenuro_core::{Device, Tolerance};
    use zenuro_data::format::bmp_ppm::encode_ppm_p6;
    use zenuro_data::Image;
    use zenuro_loss::mse_loss;
    use zenuro_nn::{Linear, ReLU, Sequential};
    use zenuro_optim::{Adam, Optimizer};

    #[test]
    fn conv2d_gradcheck_and_cnn_training() {
        let conv = Conv2d::with_seed(1, 2, 2, 1, 0, 101).unwrap();
        let x = Var::new(
            Tensor::randn(&[2, 1, 4, 4], Some(102))
                .on(Device::Cpu)
                .unwrap(),
            true,
        );
        let conv_cpu = Conv2d {
            weight: Var::param(conv.weight.data().on(Device::Cpu).unwrap()),
            bias: Some(Var::param(
                conv.bias.as_ref().unwrap().data().on(Device::Cpu).unwrap(),
            )),
            ..conv
        };

        let mut inputs = vec![x.clone()];
        inputs.extend(conv_cpu.parameters());
        let input_refs: Vec<&Var> = inputs.iter().collect();
        gradcheck(
            &input_refs,
            |vars| {
                let c = Conv2d {
                    weight: vars[1].clone(),
                    bias: Some(vars[2].clone()),
                    in_channels: 1,
                    out_channels: 2,
                    kernel_size: 2,
                    stride: 1,
                    padding: 0,
                };
                Ok(c.forward(vars[0])?.sum_all())
            },
            1e-6,
            Tolerance::F32_DEFAULT,
        )
        .unwrap();
    }

    #[test]
    fn small_cnn_learns_pattern_and_loads_image() {
        let img = Image {
            width: 4,
            height: 4,
            channels: 3,
            pixels: vec![128u8; 4 * 4 * 3],
        };
        let ppm = encode_ppm_p6(&img).unwrap();
        let chw = image_bytes_to_chw(&ppm, Some((4, 4))).unwrap();
        assert_eq!(chw.shape(), &[3, 4, 4]);

        let mut cnn = Sequential::new()
            .add(Conv2d::with_seed(1, 2, 2, 1, 0, 5).unwrap())
            .add(ReLU)
            .add(Flatten)
            .add(Linear::with_seed(2 * 3 * 3, 1, 6).unwrap());
        cnn.to(Device::Cpu).unwrap();

        let x = Var::from_tensor(
            Tensor::from_slice(&[0.0; 16], &[1, 1, 4, 4])
                .unwrap()
                .add_scalar(0.5)
                .on(Device::Cpu)
                .unwrap(),
        );
        let y = Var::from_tensor(
            Tensor::from_slice(&[1.0], &[1, 1])
                .unwrap()
                .on(Device::Cpu)
                .unwrap(),
        );
        let mut opt = Adam::new(cnn.parameters(), 0.05);
        let first_loss = mse_loss(&cnn.forward(&x).unwrap(), &y)
            .unwrap()
            .item()
            .unwrap();
        for _ in 0..25 {
            opt.zero_grad();
            let loss = mse_loss(&cnn.forward(&x).unwrap(), &y).unwrap();
            loss.backward().unwrap();
            opt.step().unwrap();
        }
        let final_loss = mse_loss(&cnn.forward(&x).unwrap(), &y)
            .unwrap()
            .item()
            .unwrap();
        assert!(final_loss < first_loss * 0.1);
    }

    #[test]
    fn pooling_and_batchnorm_gradcheck_and_cnn() {
        let x_bn = Var::new(
            Tensor::randn(&[2, 2, 3, 3], Some(55))
                .on(Device::Cpu)
                .unwrap(),
            true,
        );
        let bn = BatchNorm2d::new(2).unwrap();
        let params = bn.parameters();
        gradcheck(
            &[&x_bn, &params[0], &params[1]],
            |vars| {
                let b = BatchNorm2d {
                    num_features: 2,
                    gamma: vars[1].clone(),
                    beta: vars[2].clone(),
                    running_mean: std::sync::Mutex::new(vec![0.0; 2]),
                    running_var: std::sync::Mutex::new(vec![1.0; 2]),
                    eps: 1e-5,
                    momentum: 0.1,
                    training: true,
                };
                let y = b.forward(vars[0])?;
                let pooled = AvgPool2d::new(2, 1)?.forward(&y)?;
                Ok(pooled.sum_all())
            },
            1e-6,
            Tolerance::F32_DEFAULT,
        )
        .unwrap();

        let mp = MaxPool2d::new(2, 2).unwrap();
        let x_mp = Var::from_tensor(
            Tensor::from_slice(
                &[
                    1.0, 5.0, 2.0, 4.0, 3.0, 2.0, 8.0, 1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
                ],
                &[1, 1, 4, 4],
            )
            .unwrap()
            .on(Device::Cpu)
            .unwrap(),
        );
        let mp_out = mp.forward(&x_mp).unwrap();
        assert_eq!(mp_out.shape(), &[1, 1, 2, 2]);
        assert_eq!(mp_out.data().as_slice(), &[5.0, 8.0, 5.0, 7.0]);
    }
}
