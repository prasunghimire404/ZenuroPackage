use zenuro_core::{Device, Error, Result};
use zenuro_nn::Linear;
use zenuro_tensor::Tensor;

#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedTensor {
    pub data: Vec<i8>,
    pub scale: f64,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantMetrics {
    pub rmse: f64,
    pub max_abs_error: f64,
    pub f64_bytes: usize,
    pub int8_bytes: usize,
    pub compression_ratio: f64,
}

impl QuantizedTensor {
    pub fn from_tensor(t: &Tensor) -> Result<Self> {
        if t.numel() == 0 {
            return Err(Error::EmptyTensor);
        }
        let vals = t.as_slice();
        let max_abs = vals.iter().copied().map(f64::abs).fold(0.0f64, f64::max);
        let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
        let data: Vec<i8> = vals
            .iter()
            .map(|&v| (v / scale).round().clamp(-127.0, 127.0) as i8)
            .collect();
        Ok(Self {
            data,
            scale,
            shape: t.shape().to_vec(),
        })
    }

    pub fn dequantize(&self, device: Device) -> Result<Tensor> {
        let vals: Vec<f64> = self
            .data
            .iter()
            .map(|&q| f64::from(q) * self.scale)
            .collect();
        Tensor::from_vec(vals, &self.shape)?.to_device(device)
    }

    pub fn int8_bytes(&self) -> usize {
        self.data.len() + std::mem::size_of::<f64>()
    }

    pub fn evaluate_error(&self, original: &Tensor) -> Result<QuantMetrics> {
        let orig = original.as_slice();
        if orig.len() != self.data.len() {
            return Err(Error::ShapeMismatch {
                expected: self.shape.clone(),
                got: original.shape().to_vec(),
            });
        }
        let mut sq_sum = 0.0;
        let mut max_abs_error = 0.0f64;
        for (&o, &q) in orig.iter().zip(&self.data) {
            let err = (o - f64::from(q) * self.scale).abs();
            sq_sum += err * err;
            max_abs_error = max_abs_error.max(err);
        }
        let f64_bytes = std::mem::size_of_val(orig);
        let int8_bytes = self.int8_bytes();
        Ok(QuantMetrics {
            rmse: (sq_sum / (orig.len() as f64)).sqrt(),
            max_abs_error,
            f64_bytes,
            int8_bytes,
            compression_ratio: (f64_bytes as f64) / (int8_bytes as f64),
        })
    }
}

pub fn quantize_int8(t: &Tensor) -> Result<QuantizedTensor> {
    QuantizedTensor::from_tensor(t)
}

pub struct QuantizedLinear {
    pub weight_q: QuantizedTensor,
    pub bias: Option<Vec<f64>>,
    pub in_features: usize,
    pub out_features: usize,
}

impl QuantizedLinear {
    pub fn from_linear(layer: &Linear) -> Result<Self> {
        let w = layer.weight.data();
        let shape = w.shape().to_vec();
        if shape.len() != 2 {
            return Err(Error::ShapeMismatch {
                expected: vec![0, 0],
                got: shape,
            });
        }
        let weight_q = QuantizedTensor::from_tensor(&w)?;
        let bias = layer.bias.as_ref().map(|b| b.data().as_slice().to_vec());
        Ok(Self {
            weight_q,
            bias,
            in_features: shape[1],
            out_features: shape[0],
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        quantized_linear(x, &self.weight_q, self.bias.as_deref())
    }
}

pub fn quantized_linear(
    x: &Tensor,
    weight_q: &QuantizedTensor,
    bias: Option<&[f64]>,
) -> Result<Tensor> {
    if x.ndim() != 2 || weight_q.shape.len() != 2 {
        return Err(Error::ShapeMismatch {
            expected: vec![1, weight_q.shape.get(1).copied().unwrap_or(0)],
            got: x.shape().to_vec(),
        });
    }
    let batch = x.shape()[0];
    let in_f = x.shape()[1];
    let out_f = weight_q.shape[0];
    if in_f != weight_q.shape[1] {
        return Err(Error::ShapeMismatch {
            expected: vec![batch, weight_q.shape[1]],
            got: x.shape().to_vec(),
        });
    }
    if let Some(b) = bias {
        if b.len() != out_f {
            return Err(Error::ShapeMismatch {
                expected: vec![out_f],
                got: vec![b.len()],
            });
        }
    }

    let x_q = QuantizedTensor::from_tensor(x)?;
    let comb_scale = x_q.scale * weight_q.scale;
    let mut out = Vec::with_capacity(batch * out_f);

    for r in 0..batch {
        let x_row = &x_q.data[r * in_f..(r + 1) * in_f];
        for c in 0..out_f {
            let w_row = &weight_q.data[c * in_f..(c + 1) * in_f];
            let mut acc: i32 = 0;
            for (&xv, &wv) in x_row.iter().zip(w_row.iter()) {
                acc += i32::from(xv) * i32::from(wv);
            }
            let val = f64::from(acc) * comb_scale + bias.map_or(0.0, |b| b[c]);
            out.push(val);
        }
    }

    Tensor::from_vec(out, &[batch, out_f])?.to_device(x.device())
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_autograd::Var;
    use zenuro_nn::Module;

    #[test]
    fn int8_quantization_roundtrip_and_linear_accuracy() {
        let layer = Linear::with_seed(32, 16, 42).unwrap();
        let w = layer.weight.data();
        let w_q = quantize_int8(&w).unwrap();
        let metrics = w_q.evaluate_error(&w).unwrap();
        assert!(metrics.compression_ratio > 7.5);
        assert!(metrics.rmse < 0.01);

        let q_lin = QuantizedLinear::from_linear(&layer).unwrap();
        let x = Tensor::randn(&[8, 32], Some(99)).on(w.device()).unwrap();
        let ref_y = layer.forward(&Var::from_tensor(x.clone())).unwrap().data();
        let q_y = q_lin.forward(&x).unwrap();
        assert_eq!(ref_y.shape(), q_y.shape());

        let diff: f64 = ref_y
            .as_slice()
            .iter()
            .zip(q_y.as_slice())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(diff < 0.05, "max quantized linear error too high: {diff}");
    }

    #[test]
    fn per_channel_int8_and_packed_int4_quantization() {
        let w =
            Tensor::from_slice(&[0.1, -0.2, 0.3, -0.4, 10.0, -20.0, 30.0, -40.0], &[2, 4]).unwrap();

        let pc = quantize_int8_per_channel(&w, 0).unwrap();
        assert_eq!(pc.scales.len(), 2);
        let deq_pc = pc.dequantize(Device::Cpu).unwrap();
        let max_err: f64 = w
            .as_slice()
            .iter()
            .zip(deq_pc.as_slice())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 0.25, "per-channel max error too high: {max_err}");

        let q4 = quantize_int4(&w).unwrap();
        assert_eq!(q4.packed.len(), 4);
        assert!(q4.compression_ratio_vs_f64() > 5.0);
        let deq_q4 = q4.dequantize(Device::Cpu).unwrap();
        assert_eq!(deq_q4.shape(), &[2, 4]);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedPerChannel {
    pub data: Vec<i8>,
    pub scales: Vec<f64>,
    pub shape: Vec<usize>,
    pub axis: usize,
}

pub fn quantize_int8_per_channel(t: &Tensor, axis: usize) -> Result<QuantizedPerChannel> {
    if t.ndim() != 2 || axis > 1 {
        return Err(Error::InvalidAxis {
            axis,
            ndim: t.ndim(),
        });
    }
    let (rows, cols) = (t.shape()[0], t.shape()[1]);
    let n_ch = t.shape()[axis];
    let src = t.as_slice();
    let mut scales = Vec::with_capacity(n_ch);
    let mut data = vec![0i8; src.len()];

    if axis == 0 {
        for r in 0..rows {
            let row = &src[r * cols..(r + 1) * cols];
            let max_abs = row.iter().copied().map(f64::abs).fold(0.0f64, f64::max);
            let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
            scales.push(scale);
            for (c, &v) in row.iter().enumerate() {
                data[r * cols + c] = (v / scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
    } else {
        for c in 0..cols {
            let mut max_abs = 0.0f64;
            for r in 0..rows {
                max_abs = max_abs.max(src[r * cols + c].abs());
            }
            let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
            scales.push(scale);
            for r in 0..rows {
                data[r * cols + c] = (src[r * cols + c] / scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }

    Ok(QuantizedPerChannel {
        data,
        scales,
        shape: t.shape().to_vec(),
        axis,
    })
}

impl QuantizedPerChannel {
    pub fn dequantize(&self, device: Device) -> Result<Tensor> {
        let (rows, cols) = (self.shape[0], self.shape[1]);
        let mut out = vec![0.0f64; self.data.len()];
        for r in 0..rows {
            for c in 0..cols {
                let s_idx = if self.axis == 0 { r } else { c };
                out[r * cols + c] = f64::from(self.data[r * cols + c]) * self.scales[s_idx];
            }
        }
        Tensor::from_vec(out, &self.shape)?.to_device(device)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedInt4Tensor {
    pub packed: Vec<u8>,
    pub scale: f64,
    pub shape: Vec<usize>,
    pub numel: usize,
}

pub fn quantize_int4(t: &Tensor) -> Result<QuantizedInt4Tensor> {
    if t.numel() == 0 {
        return Err(Error::EmptyTensor);
    }
    let vals = t.as_slice();
    let max_abs = vals.iter().copied().map(f64::abs).fold(0.0f64, f64::max);
    let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 7.0 };
    let mut packed = Vec::with_capacity(vals.len().div_ceil(2));
    for pair in vals.chunks(2) {
        let q0 = ((pair[0] / scale).round().clamp(-7.0, 7.0) as i8 + 8) as u8;
        let q1 = pair.get(1).map_or(8u8, |&v| {
            ((v / scale).round().clamp(-7.0, 7.0) as i8 + 8) as u8
        });
        packed.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
    }
    Ok(QuantizedInt4Tensor {
        packed,
        scale,
        shape: t.shape().to_vec(),
        numel: vals.len(),
    })
}

impl QuantizedInt4Tensor {
    pub fn dequantize(&self, device: Device) -> Result<Tensor> {
        let mut out = Vec::with_capacity(self.numel);
        for &byte in &self.packed {
            let q0 = i8::try_from(byte & 0x0F).unwrap_or(8) - 8;
            out.push(f64::from(q0) * self.scale);
            if out.len() < self.numel {
                let q1 = i8::try_from((byte >> 4) & 0x0F).unwrap_or(8) - 8;
                out.push(f64::from(q1) * self.scale);
            }
        }
        Tensor::from_vec(out, &self.shape)?.to_device(device)
    }

    pub fn compression_ratio_vs_f64(&self) -> f64 {
        let orig_bytes = (self.numel * std::mem::size_of::<f64>()) as f64;
        let q_bytes = (self.packed.len() + std::mem::size_of::<f64>()) as f64;
        orig_bytes / q_bytes
    }
}
