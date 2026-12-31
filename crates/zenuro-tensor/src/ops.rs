use crate::shape::{
    broadcast_shape, broadcast_strides, linear_to_indices, numel, validate_axis, BroadcastStepper,
};
use crate::Tensor;
use std::ops::{Add, Div, Mul, Neg, Sub};
use zenuro_core::{DType, Error, Result};

impl Tensor {
    #[inline]
    pub(crate) fn check_device_compat(&self, other: &Self) -> Result<()> {
        if self.device != other.device {
            Err(Error::DeviceMismatch {
                expected: self.device,
                got: other.device,
            })
        } else {
            Ok(())
        }
    }

    fn gpu_elementwise_op(&self, other: &Self, op_code: u32) -> Result<Option<Self>> {
        if self.shape != other.shape || self.is_empty() {
            return Ok(None);
        }
        let (Some((backend, lhs_buf)), Some((_, rhs_buf))) = (self.gpu_parts(), other.gpu_parts())
        else {
            return Ok(None);
        };
        let out_buf = backend.elementwise_buf(lhs_buf, rhs_buf, op_code)?;
        Ok(Some(Self::from_gpu_buf(
            std::sync::Arc::clone(backend),
            out_buf,
            self.shape.clone(),
            self.dtype,
        )))
    }

    fn binary_broadcast_op<F>(&self, other: &Self, gpu_op: Option<u32>, op: F) -> Result<Self>
    where
        F: Fn(f64, f64) -> f64,
    {
        self.check_device_compat(other)?;

        if let Some(code) = gpu_op {
            if let Some(gpu_res) = self.gpu_elementwise_op(other, code)? {
                return Ok(gpu_res);
            }
        }

        if self.shape == other.shape {
            let lhs = self.as_slice();
            let rhs = other.as_slice();
            let data = lhs
                .iter()
                .zip(rhs.iter())
                .map(|(&a, &b)| op(a, b))
                .collect();
            return Self::from_vec(data, &self.shape)?.on(self.device);
        }

        let b_shape = broadcast_shape(&self.shape, &other.shape)?;
        let mut stepper = BroadcastStepper::new(
            &b_shape,
            &self.shape,
            &self.strides,
            &other.shape,
            &other.strides,
        )?;

        let lhs = self.as_slice();
        let rhs = other.as_slice();
        let mut out_data = Vec::with_capacity(stepper.total_elements());
        while let Some((off_a, off_b)) = stepper.step() {
            out_data.push(op(lhs[off_a], rhs[off_b]));
        }

        Self::from_vec(out_data, &b_shape)?.on(self.device)
    }

    pub fn add(&self, other: &Self) -> Result<Self> {
        self.binary_broadcast_op(other, Some(0), |a, b| a + b)
    }

    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.binary_broadcast_op(other, Some(1), |a, b| a - b)
    }

    pub fn mul(&self, other: &Self) -> Result<Self> {
        self.binary_broadcast_op(other, Some(2), |a, b| a * b)
    }

    pub fn div(&self, other: &Self) -> Result<Self> {
        self.binary_broadcast_op(other, Some(3), |a, b| a / b)
    }

    pub fn pow(&self, other: &Self) -> Result<Self> {
        self.binary_broadcast_op(other, None, |a, b| a.powf(b))
    }

    pub fn maximum(&self, other: &Self) -> Result<Self> {
        self.binary_broadcast_op(other, None, |a, b| a.max(b))
    }

    pub fn minimum(&self, other: &Self) -> Result<Self> {
        self.binary_broadcast_op(other, None, |a, b| a.min(b))
    }

    pub fn add_scalar(&self, val: f64) -> Self {
        self.map_unary(|x| x + val)
    }

    pub fn sub_scalar(&self, val: f64) -> Self {
        self.map_unary(|x| x - val)
    }

    pub fn mul_scalar(&self, val: f64) -> Self {
        self.map_unary(|x| x * val)
    }

    pub fn div_scalar(&self, val: f64) -> Result<Self> {
        if val == 0.0 {
            return Err(Error::NumericalError("division by zero scalar".into()));
        }
        let inv = 1.0 / val;
        Ok(self.mul_scalar(inv))
    }

    pub fn pow_scalar(&self, exp: f64) -> Self {
        self.map_unary(|x| x.powf(exp))
    }

    pub fn neg(&self) -> Self {
        self.map_unary(|x| -x)
    }

    pub fn abs(&self) -> Self {
        self.map_unary(f64::abs)
    }

    pub fn exp(&self) -> Self {
        self.map_unary(f64::exp)
    }

    pub fn log(&self) -> Result<Self> {
        let src = self.as_slice();
        let mut data = Vec::with_capacity(src.len());
        for &x in src {
            if x <= 0.0 {
                return Err(Error::NumericalError(format!(
                    "log of non-positive value {x}"
                )));
            }
            data.push(x.ln());
        }
        Self::from_vec(data, &self.shape)?.on(self.device)
    }

    pub fn sqrt(&self) -> Result<Self> {
        let src = self.as_slice();
        let mut data = Vec::with_capacity(src.len());
        for &x in src {
            if x < 0.0 {
                return Err(Error::NumericalError(format!("sqrt of negative value {x}")));
            }
            data.push(x.sqrt());
        }
        Self::from_vec(data, &self.shape)?.on(self.device)
    }

    pub fn sin(&self) -> Self {
        self.map_unary(f64::sin)
    }

    pub fn cos(&self) -> Self {
        self.map_unary(f64::cos)
    }

    pub fn tanh(&self) -> Self {
        self.map_unary(f64::tanh)
    }

    pub fn clamp(&self, min: f64, max: f64) -> Self {
        self.map_unary(|x| x.clamp(min, max))
    }

    pub fn eq_tensor(&self, other: &Self) -> Result<Self> {
        let res = self.binary_broadcast_op(other, None, |a, b| if a == b { 1.0 } else { 0.0 })?;
        res.to_dtype(DType::Bool)
    }

    pub fn ne_tensor(&self, other: &Self) -> Result<Self> {
        let res = self.binary_broadcast_op(other, None, |a, b| if a != b { 1.0 } else { 0.0 })?;
        res.to_dtype(DType::Bool)
    }

    pub fn gt_tensor(&self, other: &Self) -> Result<Self> {
        let res = self.binary_broadcast_op(other, None, |a, b| if a > b { 1.0 } else { 0.0 })?;
        res.to_dtype(DType::Bool)
    }

    pub fn ge_tensor(&self, other: &Self) -> Result<Self> {
        let res = self.binary_broadcast_op(other, None, |a, b| if a >= b { 1.0 } else { 0.0 })?;
        res.to_dtype(DType::Bool)
    }

    pub fn lt_tensor(&self, other: &Self) -> Result<Self> {
        let res = self.binary_broadcast_op(other, None, |a, b| if a < b { 1.0 } else { 0.0 })?;
        res.to_dtype(DType::Bool)
    }

    pub fn le_tensor(&self, other: &Self) -> Result<Self> {
        let res = self.binary_broadcast_op(other, None, |a, b| if a <= b { 1.0 } else { 0.0 })?;
        res.to_dtype(DType::Bool)
    }

    pub fn sum_all(&self) -> f64 {
        if let Some((backend, buf)) = self.gpu_parts() {
            if !self.is_empty() {
                if let Ok(sum) = backend.reduce_buf(buf, 0) {
                    return f64::from(sum);
                }
            }
        }
        self.as_slice().iter().sum()
    }

    pub fn mean_all(&self) -> Result<f64> {
        if self.is_empty() {
            return Err(Error::EmptyTensor);
        }
        Ok(self.sum_all() / (self.numel() as f64))
    }

    pub fn max_all(&self) -> Result<f64> {
        if self.is_empty() {
            return Err(Error::EmptyTensor);
        }
        if let Some((backend, buf)) = self.gpu_parts() {
            return Ok(f64::from(backend.reduce_buf(buf, 1)?));
        }
        let max_val = self
            .as_slice()
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        Ok(max_val)
    }

    pub fn min_all(&self) -> Result<f64> {
        if self.is_empty() {
            return Err(Error::EmptyTensor);
        }
        let min_val = self
            .as_slice()
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        Ok(min_val)
    }

    fn reduce_axis<F, Init>(&self, axis: usize, keepdims: bool, init: Init, op: F) -> Result<Self>
    where
        F: Fn(f64, f64) -> f64,
        Init: Fn() -> f64,
    {
        validate_axis(axis, self.ndim())?;
        if self.is_empty() {
            return Err(Error::EmptyTensor);
        }

        let mut out_shape = self.shape.clone();
        out_shape[axis] = 1;
        let out_numel = numel(&out_shape);
        let mut out_data = vec![init(); out_numel];
        let src_data = self.as_slice();

        let axis_len = self.shape[axis];
        for (linear_out, slot) in out_data.iter_mut().enumerate() {
            let mut coords = linear_to_indices(linear_out, &out_shape);
            let mut acc = init();
            for k in 0..axis_len {
                coords[axis] = k;
                let src_linear = crate::shape::indices_to_linear(&coords, &self.strides);
                acc = op(acc, src_data[src_linear]);
            }
            *slot = acc;
        }

        let mut res = Self::from_vec(out_data, &out_shape)?.on(self.device)?;
        if !keepdims {
            res = res.squeeze(Some(axis))?;
        }
        Ok(res)
    }

    pub fn sum(&self, axis: usize, keepdims: bool) -> Result<Self> {
        self.reduce_axis(axis, keepdims, || 0.0, |acc, x| acc + x)
    }

    pub fn mean(&self, axis: usize, keepdims: bool) -> Result<Self> {
        validate_axis(axis, self.ndim())?;
        let len = self.shape[axis] as f64;
        let s = self.sum(axis, keepdims)?;
        s.div_scalar(len)
    }

    pub fn max(&self, axis: usize, keepdims: bool) -> Result<Self> {
        self.reduce_axis(axis, keepdims, || f64::NEG_INFINITY, f64::max)
    }

    pub fn min(&self, axis: usize, keepdims: bool) -> Result<Self> {
        self.reduce_axis(axis, keepdims, || f64::INFINITY, f64::min)
    }

    pub fn argmax_all(&self) -> Result<usize> {
        if self.is_empty() {
            return Err(Error::EmptyTensor);
        }
        let data = self.as_slice();
        let mut best_idx = 0;
        let mut best_val = data[0];
        for (i, &val) in data.iter().enumerate().skip(1) {
            if val > best_val {
                best_val = val;
                best_idx = i;
            }
        }
        Ok(best_idx)
    }

    pub fn argmin_all(&self) -> Result<usize> {
        if self.is_empty() {
            return Err(Error::EmptyTensor);
        }
        let data = self.as_slice();
        let mut best_idx = 0;
        let mut best_val = data[0];
        for (i, &val) in data.iter().enumerate().skip(1) {
            if val < best_val {
                best_val = val;
                best_idx = i;
            }
        }
        Ok(best_idx)
    }

    fn arg_reduce_axis<F>(&self, axis: usize, keepdims: bool, is_better: F) -> Result<Self>
    where
        F: Fn(f64, f64) -> bool,
    {
        validate_axis(axis, self.ndim())?;
        if self.is_empty() {
            return Err(Error::EmptyTensor);
        }

        let mut out_shape = self.shape.clone();
        out_shape[axis] = 1;
        let out_numel = numel(&out_shape);
        let mut out_data = vec![0.0; out_numel];
        let src_data = self.as_slice();

        let axis_len = self.shape[axis];
        for (linear_out, slot) in out_data.iter_mut().enumerate() {
            let mut coords = linear_to_indices(linear_out, &out_shape);
            coords[axis] = 0;
            let first_offset = crate::shape::indices_to_linear(&coords, &self.strides);
            let mut best_val = src_data[first_offset];
            let mut best_idx = 0;

            for k in 1..axis_len {
                coords[axis] = k;
                let src_linear = crate::shape::indices_to_linear(&coords, &self.strides);
                let val = src_data[src_linear];
                if is_better(val, best_val) {
                    best_val = val;
                    best_idx = k;
                }
            }
            *slot = best_idx as f64;
        }

        let mut res = Self::from_vec(out_data, &out_shape)?.on(self.device)?;
        res = res.to_dtype(DType::I64)?;
        if !keepdims {
            res = res.squeeze(Some(axis))?;
        }
        Ok(res)
    }

    pub fn argmax(&self, axis: usize, keepdims: bool) -> Result<Self> {
        self.arg_reduce_axis(axis, keepdims, |val, best| val > best)
    }

    pub fn argmin(&self, axis: usize, keepdims: bool) -> Result<Self> {
        self.arg_reduce_axis(axis, keepdims, |val, best| val < best)
    }

    pub fn dot(&self, other: &Self) -> Result<f64> {
        self.check_device_compat(other)?;
        if self.ndim() != 1 || other.ndim() != 1 {
            return Err(Error::ShapeMismatch {
                expected: vec![self.ndim()],
                got: vec![other.ndim()],
            });
        }
        zenuro_math::dot(self.as_slice(), other.as_slice())
    }

    /// Matrix multiplication conforming to standard PyTorch / NumPy semantics:
    /// - 1D @ 1D: dot product (returns scalar 0D tensor)
    /// - 2D @ 2D: matrix multiplication `(m, k) @ (k, n) -> (m, n)` (runs WGSL shader on GPU)
    /// - 1D @ 2D: vector-matrix `(k,) @ (k, n) -> (n,)`
    /// - 2D @ 1D: matrix-vector `(m, k) @ (k,) -> (m,)`
    /// - Batched: `(..., m, k) @ (..., k, n) -> (..., m, n)` with batch broadcasting.
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        self.check_device_compat(other)?;

        let l_ndim = self.ndim();
        let r_ndim = other.ndim();

        if l_ndim == 1 && r_ndim == 1 {
            let val = self.dot(other)?;
            return Self::scalar(val).on(self.device);
        }

        if l_ndim == 1 && r_ndim == 2 {
            let expanded_lhs = self.unsqueeze(0)?;
            let res = expanded_lhs.matmul(other)?;
            return res.squeeze(Some(0));
        }

        if l_ndim == 2 && r_ndim == 1 {
            let expanded_rhs = other.unsqueeze(1)?;
            let res = self.matmul(&expanded_rhs)?;
            return res.squeeze(Some(1));
        }

        if l_ndim == 2 && r_ndim == 2 {
            let (m, k1) = (self.shape[0], self.shape[1]);
            let (k2, n) = (other.shape[0], other.shape[1]);
            if k1 != k2 {
                return Err(Error::ShapeMismatch {
                    expected: vec![m, k1],
                    got: vec![k2, n],
                });
            }
            if let (Some((backend, lhs_buf)), Some((_, rhs_buf))) =
                (self.gpu_parts(), other.gpu_parts())
            {
                if m > 0 && k1 > 0 && n > 0 {
                    let out_buf = backend.matmul_buf(lhs_buf, rhs_buf, m, k1, n)?;
                    return Ok(Self::from_gpu_buf(
                        std::sync::Arc::clone(backend),
                        out_buf,
                        vec![m, n],
                        self.dtype,
                    ));
                }
            }
            let out = zenuro_math::matmul(self.as_slice(), other.as_slice(), m, k1, n)?;
            return Self::from_vec(out, &[m, n])?.on(self.device);
        }

        if l_ndim < 2 || r_ndim < 2 {
            return Err(Error::ShapeMismatch {
                expected: vec![2],
                got: vec![l_ndim, r_ndim],
            });
        }

        let (m, k1) = (self.shape[l_ndim - 2], self.shape[l_ndim - 1]);
        let (k2, n) = (other.shape[r_ndim - 2], other.shape[r_ndim - 1]);
        if k1 != k2 {
            return Err(Error::ShapeMismatch {
                expected: vec![m, k1],
                got: vec![k2, n],
            });
        }

        let batch_lhs = &self.shape[..l_ndim - 2];
        let batch_rhs = &other.shape[..r_ndim - 2];
        let batch_out = broadcast_shape(batch_lhs, batch_rhs)?;

        let mut out_shape = batch_out.clone();
        out_shape.push(m);
        out_shape.push(n);

        let batch_total = numel(&batch_out);
        let mat_out_len = m * n;
        let mut out_data = vec![0.0; batch_total * mat_out_len];

        let b_strides_lhs = broadcast_strides(batch_lhs, &self.strides[..l_ndim - 2], &batch_out)?;
        let b_strides_rhs = broadcast_strides(batch_rhs, &other.strides[..r_ndim - 2], &batch_out)?;

        let mat_stride_lhs_row = self.strides[l_ndim - 2];
        let mat_stride_lhs_col = self.strides[l_ndim - 1];
        let mat_stride_rhs_row = other.strides[r_ndim - 2];
        let mat_stride_rhs_col = other.strides[r_ndim - 1];

        let lhs_data = self.as_slice();
        let rhs_data = other.as_slice();

        for b_linear in 0..batch_total {
            let coords = linear_to_indices(b_linear, &batch_out);
            let b_off_lhs = crate::shape::indices_to_linear(&coords, &b_strides_lhs);
            let b_off_rhs = crate::shape::indices_to_linear(&coords, &b_strides_rhs);

            let out_base = b_linear * mat_out_len;

            for i in 0..m {
                for p in 0..k1 {
                    let a_val =
                        lhs_data[b_off_lhs + i * mat_stride_lhs_row + p * mat_stride_lhs_col];
                    for j in 0..n {
                        let b_val =
                            rhs_data[b_off_rhs + p * mat_stride_rhs_row + j * mat_stride_rhs_col];
                        out_data[out_base + i * n + j] += a_val * b_val;
                    }
                }
            }
        }

        Self::from_vec(out_data, &out_shape)?.on(self.device)
    }

    /// Strict 3D batched matrix multiplication `(B, M, K) @ (B, K, N) -> (B, M, N)`.
    pub fn bmm(&self, other: &Self) -> Result<Self> {
        if self.ndim() != 3 || other.ndim() != 3 {
            return Err(Error::ShapeMismatch {
                expected: vec![3, 3],
                got: vec![self.ndim(), other.ndim()],
            });
        }
        self.matmul(other)
    }
}

impl Add<&Tensor> for &Tensor {
    type Output = Result<Tensor>;
    fn add(self, rhs: &Tensor) -> Self::Output {
        Tensor::add(self, rhs)
    }
}

impl Add<Tensor> for &Tensor {
    type Output = Result<Tensor>;
    fn add(self, rhs: Tensor) -> Self::Output {
        Tensor::add(self, &rhs)
    }
}

impl Sub<&Tensor> for &Tensor {
    type Output = Result<Tensor>;
    fn sub(self, rhs: &Tensor) -> Self::Output {
        Tensor::sub(self, rhs)
    }
}

impl Sub<Tensor> for &Tensor {
    type Output = Result<Tensor>;
    fn sub(self, rhs: Tensor) -> Self::Output {
        Tensor::sub(self, &rhs)
    }
}

impl Mul<&Tensor> for &Tensor {
    type Output = Result<Tensor>;
    fn mul(self, rhs: &Tensor) -> Self::Output {
        Tensor::mul(self, rhs)
    }
}

impl Mul<Tensor> for &Tensor {
    type Output = Result<Tensor>;
    fn mul(self, rhs: Tensor) -> Self::Output {
        Tensor::mul(self, &rhs)
    }
}

impl Div<&Tensor> for &Tensor {
    type Output = Result<Tensor>;
    fn div(self, rhs: &Tensor) -> Self::Output {
        Tensor::div(self, rhs)
    }
}

impl Div<Tensor> for &Tensor {
    type Output = Result<Tensor>;
    fn div(self, rhs: Tensor) -> Self::Output {
        Tensor::div(self, &rhs)
    }
}

impl Neg for &Tensor {
    type Output = Tensor;
    fn neg(self) -> Self::Output {
        Tensor::neg(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::{Device, Tolerance};

    #[test]
    fn gpu_resident_ops_execute_and_match_cpu() {
        let a_gpu = match Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2])
            .unwrap()
            .on(Device::gpu(0))
        {
            Ok(t) => t,
            Err(err) => {
                eprintln!("[SKIP] gpu_resident_ops_execute_and_match_cpu: {err}");
                return;
            }
        };
        assert!(a_gpu.is_gpu_resident());
        assert_eq!(a_gpu.device(), Device::Gpu(0));

        let b_gpu = Tensor::from_slice(&[5.0, 6.0, 7.0, 8.0], &[2, 2])
            .unwrap()
            .on(Device::gpu(0))
            .unwrap();
        let prod_gpu = a_gpu.matmul(&b_gpu).unwrap();
        assert!(prod_gpu.is_gpu_resident());

        let added_gpu = prod_gpu.add(&a_gpu).unwrap();
        assert!(added_gpu.is_gpu_resident());

        let sum_gpu = added_gpu.sum_all();
        let a_cpu = a_gpu.to_device(Device::Cpu).unwrap();
        let b_cpu = b_gpu.to_device(Device::Cpu).unwrap();
        let ref_t = a_cpu.matmul(&b_cpu).unwrap().add(&a_cpu).unwrap();

        assert!(Tolerance::F32_DEFAULT.is_close(sum_gpu, ref_t.sum_all()));
        for (&gv, &cv) in added_gpu.as_slice().iter().zip(ref_t.as_slice()) {
            assert!(Tolerance::F32_DEFAULT.is_close(gv, cv));
        }
    }

    #[test]
    fn elementwise_broadcasting() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();
        let b = Tensor::from_vec(vec![10.0, 20.0, 30.0], &[3])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();

        let sum = a.add(&b).unwrap();
        assert_eq!(sum.shape(), &[2, 3]);
        assert_eq!(sum.as_slice(), &[11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);

        let x = Tensor::from_vec(vec![2.0, 3.0], &[2, 1]).unwrap();
        let y = Tensor::from_vec(vec![4.0, 5.0, 6.0], &[1, 3]).unwrap();
        let prod = x.mul(&y).unwrap();
        assert_eq!(prod.shape(), &[2, 3]);
        assert_eq!(prod.as_slice(), &[8.0, 10.0, 12.0, 12.0, 15.0, 18.0]);

        let bad = Tensor::ones(&[2, 4]);
        assert!(a.add(&bad).is_err());
    }

    #[test]
    fn unary_and_scalar_ops() {
        let tol = Tolerance::F64_DEFAULT;
        let a = Tensor::from_vec(vec![1.0, 4.0, 9.0], &[3]).unwrap();
        let sqrt = a.sqrt().unwrap();
        assert!(tol.is_close(sqrt.as_slice()[0], 1.0));
        assert!(tol.is_close(sqrt.as_slice()[1], 2.0));
        assert!(tol.is_close(sqrt.as_slice()[2], 3.0));

        let neg = -&a;
        assert_eq!(neg.as_slice(), &[-1.0, -4.0, -9.0]);

        let scaled = a.mul_scalar(2.0);
        assert_eq!(scaled.as_slice(), &[2.0, 8.0, 18.0]);
    }

    #[test]
    fn reductions_along_axis() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();

        let sum_rows = a.sum(0, false).unwrap();
        assert_eq!(sum_rows.shape(), &[3]);
        assert_eq!(sum_rows.as_slice(), &[5.0, 7.0, 9.0]);

        let sum_cols = a.sum(1, true).unwrap();
        assert_eq!(sum_cols.shape(), &[2, 1]);
        assert_eq!(sum_cols.as_slice(), &[6.0, 15.0]);

        let mean_rows = a.mean(0, false).unwrap();
        assert_eq!(mean_rows.as_slice(), &[2.5, 3.5, 4.5]);

        let argmax = a.argmax(1, false).unwrap();
        assert_eq!(argmax.shape(), &[2]);
        assert_eq!(argmax.as_slice(), &[2.0, 2.0]);
    }

    #[test]
    fn comparisons_work() {
        let a = Tensor::from_vec(vec![1.0, 5.0, 3.0], &[3]).unwrap();
        let b = Tensor::from_vec(vec![2.0, 4.0, 3.0], &[3]).unwrap();

        let gt = a.gt_tensor(&b).unwrap();
        assert_eq!(gt.as_slice(), &[0.0, 1.0, 0.0]);

        let eq = a.eq_tensor(&b).unwrap();
        assert_eq!(eq.as_slice(), &[0.0, 0.0, 1.0]);
    }

    #[test]
    fn matmul_comprehensive() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let b = Tensor::from_vec(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], &[3, 2]).unwrap();
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape(), &[2, 2]);
        assert_eq!(c.as_slice(), &[58.0, 64.0, 139.0, 154.0]);

        let v = Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3]).unwrap();
        let v_mat = v.matmul(&b).unwrap();
        assert_eq!(v_mat.shape(), &[2]);
        assert_eq!(v_mat.as_slice(), &[58.0, 64.0]);

        let mat_v = a.matmul(&v).unwrap();
        assert_eq!(mat_v.shape(), &[2]);
        assert_eq!(mat_v.as_slice(), &[14.0, 32.0]);

        let batch_a = Tensor::ones(&[2, 2, 3]);
        let batch_b = Tensor::ones(&[2, 3, 2]);
        let batch_c = batch_a.matmul(&batch_b).unwrap();
        assert_eq!(batch_c.shape(), &[2, 2, 2]);
        assert_eq!(batch_c.as_slice(), &[3.0; 8]);

        let op_sum = (&a + &a).unwrap();
        assert_eq!(op_sum.as_slice(), &[2.0, 4.0, 6.0, 8.0, 10.0, 12.0]);

        let op_sub = (&op_sum - &a).unwrap();
        assert_eq!(op_sub.as_slice(), a.as_slice());

        let op_mul = (&a * &a).unwrap();
        assert_eq!(op_mul.as_slice(), &[1.0, 4.0, 9.0, 16.0, 25.0, 36.0]);

        let op_div = (&op_mul / &a).unwrap();
        assert_eq!(op_div.as_slice(), a.as_slice());

        let batch_broad_a = Tensor::ones(&[2, 1, 2, 3]);
        let batch_broad_b = Tensor::ones(&[1, 3, 3, 2]);
        let batch_broad_c = batch_broad_a.matmul(&batch_broad_b).unwrap();
        assert_eq!(batch_broad_c.shape(), &[2, 3, 2, 2]);
        assert_eq!(batch_broad_c.as_slice(), &[3.0; 24]);

        assert!(a.div_scalar(0.0).is_err());
        assert!(Tensor::scalar(-1.0).log().is_err());
        assert!(Tensor::scalar(-1.0).sqrt().is_err());
        assert!(Tensor::from_vec(vec![], &[0]).unwrap().mean_all().is_err());
    }
}
