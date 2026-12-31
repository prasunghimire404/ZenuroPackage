use crate::device_discovery::{gpu_backend, resolve_device};
use crate::index::Slice;
use crate::shape::{
    broadcast_shape, broadcast_strides, compute_strides, is_c_contiguous, linear_to_indices, numel,
    validate_axis,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;
use std::fmt;
use std::ops::RangeBounds;
use std::sync::{Arc, OnceLock};
use zenuro_core::{DType, Device, Error, Result};
use zenuro_gpu::{GpuBuffer, WgpuBackend};

#[derive(Clone)]
pub(crate) enum Backing {
    Cpu(Vec<f64>),
    Gpu {
        backend: Arc<WgpuBackend>,
        buffer: Arc<GpuBuffer>,
        host: OnceLock<Vec<f64>>,
        len: usize,
    },
}

/// N-dimensional tensor backed by CPU host vectors or resident GPU storage buffers.
pub struct Tensor {
    backing: Backing,
    pub(crate) shape: Vec<usize>,
    pub(crate) strides: Vec<usize>,
    pub(crate) dtype: DType,
    pub(crate) device: Device,
}

impl Clone for Tensor {
    fn clone(&self) -> Self {
        let backing = match &self.backing {
            Backing::Cpu(v) => Backing::Cpu(v.clone()),
            Backing::Gpu {
                backend,
                buffer,
                host,
                len,
            } => {
                let cloned_host = OnceLock::new();
                if let Some(cached) = host.get() {
                    let _ = cloned_host.set(cached.clone());
                }
                Backing::Gpu {
                    backend: Arc::clone(backend),
                    buffer: Arc::clone(buffer),
                    host: cloned_host,
                    len: *len,
                }
            }
        };
        Self {
            backing,
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            dtype: self.dtype,
            device: self.device,
        }
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("shape", &self.shape)
            .field("dtype", &self.dtype)
            .field("device", &self.device)
            .field("gpu_resident", &self.is_gpu_resident())
            .finish()
    }
}

impl PartialEq for Tensor {
    fn eq(&self, other: &Self) -> bool {
        self.shape == other.shape
            && self.dtype == other.dtype
            && self.device == other.device
            && self.as_slice() == other.as_slice()
    }
}

impl Tensor {
    #[inline]
    pub(crate) fn default_device() -> Device {
        resolve_device(Device::Auto).unwrap_or(Device::Cpu)
    }

    pub(crate) fn from_cpu_parts(
        data: Vec<f64>,
        shape: Vec<usize>,
        strides: Vec<usize>,
        dtype: DType,
    ) -> Self {
        let dev = Self::default_device();
        let raw = Self {
            backing: Backing::Cpu(data),
            shape,
            strides,
            dtype,
            device: Device::Cpu,
        };
        if let Device::Gpu(_) = dev {
            raw.on(dev).unwrap_or_else(|_| Self {
                backing: Backing::Cpu(Vec::new()),
                shape: Vec::new(),
                strides: Vec::new(),
                dtype,
                device: Device::Cpu,
            })
        } else {
            raw
        }
    }

    pub(crate) fn from_gpu_buf(
        backend: Arc<WgpuBackend>,
        buffer: GpuBuffer,
        shape: Vec<usize>,
        dtype: DType,
    ) -> Self {
        let gpu_idx = backend.gpu_index;
        let strides = compute_strides(&shape);
        let len = buffer.len();
        Self {
            backing: Backing::Gpu {
                backend,
                buffer: Arc::new(buffer),
                host: OnceLock::new(),
                len,
            },
            shape,
            strides,
            dtype,
            device: Device::Gpu(gpu_idx),
        }
    }

    pub(crate) fn gpu_parts(&self) -> Option<(&Arc<WgpuBackend>, &Arc<GpuBuffer>)> {
        match &self.backing {
            Backing::Gpu {
                backend, buffer, ..
            } => Some((backend, buffer)),
            Backing::Cpu(_) => None,
        }
    }

    pub fn is_gpu_resident(&self) -> bool {
        matches!(self.backing, Backing::Gpu { .. })
    }

    pub fn gpu_buffer(&self) -> Option<&GpuBuffer> {
        match &self.backing {
            Backing::Gpu { buffer, .. } => Some(buffer.as_ref()),
            Backing::Cpu(_) => None,
        }
    }

    pub(crate) fn map_unary<F: Fn(f64) -> f64>(&self, op: F) -> Self {
        let data: Vec<f64> = self.as_slice().iter().map(|&x| op(x)).collect();
        let cpu_t = Self {
            backing: Backing::Cpu(data),
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            dtype: self.dtype,
            device: Device::Cpu,
        };
        if let Device::Gpu(_) = self.device {
            cpu_t.on(self.device).unwrap()
        } else {
            cpu_t
        }
    }

    pub fn zeros(shape: &[usize]) -> Self {
        let len = numel(shape);
        Self::from_cpu_parts(
            vec![0.0; len],
            shape.to_vec(),
            compute_strides(shape),
            DType::F64,
        )
    }

    pub fn zeros_like(other: &Self) -> Self {
        Self::zeros(&other.shape)
            .to_dtype(other.dtype)
            .and_then(|t| t.on(other.device))
            .unwrap()
    }

    pub fn ones(shape: &[usize]) -> Self {
        let len = numel(shape);
        Self::from_cpu_parts(
            vec![1.0; len],
            shape.to_vec(),
            compute_strides(shape),
            DType::F64,
        )
    }

    pub fn ones_like(other: &Self) -> Self {
        Self::ones(&other.shape)
            .to_dtype(other.dtype)
            .and_then(|t| t.on(other.device))
            .unwrap()
    }

    pub fn full(shape: &[usize], fill_value: f64) -> Self {
        let len = numel(shape);
        Self::from_cpu_parts(
            vec![fill_value; len],
            shape.to_vec(),
            compute_strides(shape),
            DType::F64,
        )
    }

    pub fn full_like(other: &Self, fill_value: f64) -> Self {
        Self::full(&other.shape, fill_value)
            .to_dtype(other.dtype)
            .and_then(|t| t.on(other.device))
            .unwrap()
    }

    pub fn scalar(val: f64) -> Self {
        Self::from_cpu_parts(vec![val], Vec::new(), Vec::new(), DType::F64)
    }

    pub fn from_vec(data: Vec<f64>, shape: &[usize]) -> Result<Self> {
        let expected_len = numel(shape);
        if data.len() != expected_len {
            return Err(Error::ShapeMismatch {
                expected: shape.to_vec(),
                got: vec![data.len()],
            });
        }
        Ok(Self::from_cpu_parts(
            data,
            shape.to_vec(),
            compute_strides(shape),
            DType::F64,
        ))
    }

    pub fn from_slice(data: &[f64], shape: &[usize]) -> Result<Self> {
        Self::from_vec(data.to_vec(), shape)
    }

    pub fn arange(start: f64, end: f64, step: f64) -> Result<Self> {
        if step == 0.0 {
            return Err(Error::InvalidConfig("step cannot be zero in arange".into()));
        }

        let mut data = Vec::new();
        let mut curr = start;

        if step > 0.0 {
            while curr < end {
                data.push(curr);
                curr += step;
            }
        } else {
            while curr > end {
                data.push(curr);
                curr += step;
            }
        }

        let len = data.len();
        Self::from_vec(data, &[len])
    }

    pub fn linspace(start: f64, end: f64, steps: usize) -> Result<Self> {
        if steps == 0 {
            return Self::from_vec(Vec::new(), &[0]);
        }
        if steps == 1 {
            return Self::from_vec(vec![start], &[1]);
        }

        let step = (end - start) / ((steps - 1) as f64);
        let mut data = Vec::with_capacity(steps);
        for i in 0..steps {
            data.push(start + (i as f64) * step);
        }
        if let Some(last) = data.last_mut() {
            *last = end;
        }

        Self::from_vec(data, &[steps])
    }

    pub fn eye(n: usize) -> Self {
        let mut data = vec![0.0; n * n];
        for i in 0..n {
            data[i * n + i] = 1.0;
        }
        Self::from_cpu_parts(data, vec![n, n], compute_strides(&[n, n]), DType::F64)
    }

    /// Generates a tensor with values drawn from uniform distribution `[0.0, 1.0)`.
    /// When `seed` is provided, generation is deterministic.
    pub fn rand(shape: &[usize], seed: Option<u64>) -> Self {
        let len = numel(shape);
        let data: Vec<f64> = match seed {
            Some(s) => {
                let mut rng = StdRng::seed_from_u64(s);
                (0..len).map(|_| rng.gen::<f64>()).collect()
            }
            None => {
                let mut rng = rand::thread_rng();
                (0..len).map(|_| rng.gen::<f64>()).collect()
            }
        };

        Self::from_cpu_parts(data, shape.to_vec(), compute_strides(shape), DType::F64)
    }

    /// Generates a tensor with values drawn from standard normal distribution `N(0, 1)`.
    /// When `seed` is provided, generation is deterministic.
    pub fn randn(shape: &[usize], seed: Option<u64>) -> Self {
        let len = numel(shape);
        let data: Vec<f64> = match seed {
            Some(s) => {
                let mut rng = StdRng::seed_from_u64(s);
                (0..len).map(|_| rng.sample(StandardNormal)).collect()
            }
            None => {
                let mut rng = rand::thread_rng();
                (0..len).map(|_| rng.sample(StandardNormal)).collect()
            }
        };

        Self::from_cpu_parts(data, shape.to_vec(), compute_strides(shape), DType::F64)
    }

    /// Places the tensor on an explicit [`Device`] (uploading to VRAM for `Device::Gpu(index)`).
    pub fn on(self, device: Device) -> Result<Self> {
        let target = resolve_device(device)?;
        if self.device == target
            && ((target == Device::Cpu && !self.is_gpu_resident())
                || (matches!(target, Device::Gpu(_))
                    && (self.is_gpu_resident() || self.is_empty())))
        {
            return Ok(self);
        }

        match target {
            Device::Cpu => {
                let host_vals = self.as_slice().to_vec();
                Ok(Self {
                    backing: Backing::Cpu(host_vals),
                    shape: self.shape,
                    strides: self.strides,
                    dtype: self.dtype,
                    device: Device::Cpu,
                })
            }
            Device::Gpu(idx) => {
                let backend = gpu_backend(idx)?;
                let len = self.numel();
                if len == 0 {
                    return Ok(Self {
                        backing: Backing::Cpu(Vec::new()),
                        shape: self.shape,
                        strides: self.strides,
                        dtype: self.dtype,
                        device: Device::Gpu(idx),
                    });
                }
                let f32_vals: Vec<f32> = self.as_slice().iter().map(|&v| v as f32).collect();
                let buf = backend.upload(&f32_vals)?;
                Ok(Self {
                    backing: Backing::Gpu {
                        backend,
                        buffer: Arc::new(buf),
                        host: OnceLock::new(),
                        len,
                    },
                    shape: self.shape,
                    strides: self.strides,
                    dtype: self.dtype,
                    device: Device::Gpu(idx),
                })
            }
            Device::Auto => unreachable!(),
        }
    }

    pub fn to_device(&self, device: Device) -> Result<Self> {
        self.clone().on(device)
    }

    pub fn to_dtype(&self, dtype: DType) -> Result<Self> {
        let mut t = self.clone();
        t.dtype = dtype;
        Ok(t)
    }

    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    #[inline]
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    #[inline]
    pub fn device(&self) -> Device {
        self.device
    }

    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    #[inline]
    pub fn numel(&self) -> usize {
        match &self.backing {
            Backing::Cpu(v) => v.len(),
            Backing::Gpu { len, .. } => *len,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.numel() == 0
    }

    #[inline]
    pub fn is_contiguous(&self) -> bool {
        is_c_contiguous(&self.shape, &self.strides)
    }

    pub fn as_slice(&self) -> &[f64] {
        match &self.backing {
            Backing::Cpu(v) => v.as_slice(),
            Backing::Gpu { buffer, host, .. } => host
                .get_or_init(|| {
                    buffer
                        .to_vec()
                        .unwrap_or_default()
                        .into_iter()
                        .map(f64::from)
                        .collect()
                })
                .as_slice(),
        }
    }

    pub fn as_slice_mut(&mut self) -> &mut [f64] {
        if let Backing::Gpu { .. } = &self.backing {
            let vals = self.as_slice().to_vec();
            self.backing = Backing::Cpu(vals);
            self.device = Device::Cpu;
        }
        match &mut self.backing {
            Backing::Cpu(v) => v.as_mut_slice(),
            Backing::Gpu { .. } => unreachable!(),
        }
    }

    #[inline]
    pub fn to_vec(&self) -> Vec<f64> {
        self.as_slice().to_vec()
    }

    pub fn item(&self) -> Result<f64> {
        if self.numel() == 1 {
            Ok(self.as_slice()[0])
        } else {
            Err(Error::ShapeMismatch {
                expected: vec![1],
                got: self.shape.clone(),
            })
        }
    }

    pub fn reshape(&self, new_shape: &[usize]) -> Result<Self> {
        if numel(new_shape) != self.numel() {
            return Err(Error::ShapeMismatch {
                expected: self.shape.clone(),
                got: new_shape.to_vec(),
            });
        }
        let mut cloned = self.clone();
        cloned.shape = new_shape.to_vec();
        cloned.strides = compute_strides(new_shape);
        Ok(cloned)
    }

    pub fn flatten(&self) -> Result<Self> {
        self.reshape(&[self.numel()])
    }

    /// Removes dimensions of size 1 (`None` = all, `Some(a)` = axis `a`).
    pub fn squeeze(&self, axis: Option<usize>) -> Result<Self> {
        let new_shape: Vec<usize> = match axis {
            Some(a) => {
                validate_axis(a, self.ndim())?;
                if self.shape[a] != 1 {
                    return Err(Error::ShapeMismatch {
                        expected: vec![1],
                        got: vec![self.shape[a]],
                    });
                }
                self.shape
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| i != a)
                    .map(|(_, &v)| v)
                    .collect()
            }
            None => self.shape.iter().copied().filter(|&v| v != 1).collect(),
        };

        self.reshape(&new_shape)
    }

    pub fn unsqueeze(&self, axis: usize) -> Result<Self> {
        if axis > self.ndim() {
            return Err(Error::InvalidAxis {
                axis,
                ndim: self.ndim(),
            });
        }
        let mut new_shape = self.shape.clone();
        new_shape.insert(axis, 1);
        self.reshape(&new_shape)
    }

    pub fn t(&self) -> Result<Self> {
        if self.ndim() != 2 {
            return Err(Error::InvalidAxis {
                axis: 1,
                ndim: self.ndim(),
            });
        }
        let (rows, cols) = (self.shape[0], self.shape[1]);
        let transposed = zenuro_math::transpose(self.as_slice(), rows, cols)?;
        Self::from_vec(transposed, &[cols, rows])?.on(self.device)
    }

    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self> {
        let ndim = self.ndim();
        validate_axis(dim0, ndim)?;
        validate_axis(dim1, ndim)?;

        if dim0 == dim1 {
            return Ok(self.clone());
        }

        let mut permutation: Vec<usize> = (0..ndim).collect();
        permutation.swap(dim0, dim1);
        self.permute(&permutation)
    }

    pub fn permute(&self, dims: &[usize]) -> Result<Self> {
        let ndim = self.ndim();
        if dims.len() != ndim {
            return Err(Error::ShapeMismatch {
                expected: (0..ndim).collect(),
                got: dims.to_vec(),
            });
        }

        let mut seen = vec![false; ndim];
        for &d in dims {
            if d >= ndim || seen[d] {
                return Err(Error::InvalidAxis { axis: d, ndim });
            }
            seen[d] = true;
        }

        let new_shape: Vec<usize> = dims.iter().map(|&d| self.shape[d]).collect();
        let new_strides = compute_strides(&new_shape);
        let mut new_data = vec![0.0; self.numel()];
        let src_data = self.as_slice();

        for (linear, &val) in src_data.iter().enumerate() {
            let orig_coords = linear_to_indices(linear, &self.shape);
            let mut new_coords = vec![0; ndim];
            for (new_dim, &orig_dim) in dims.iter().enumerate() {
                new_coords[new_dim] = orig_coords[orig_dim];
            }
            let new_linear = crate::shape::indices_to_linear(&new_coords, &new_strides);
            new_data[new_linear] = val;
        }

        Self::from_vec(new_data, &new_shape)?.on(self.device)
    }

    pub fn broadcast_to(&self, target_shape: &[usize]) -> Result<Self> {
        let b_shape = broadcast_shape(&self.shape, target_shape)?;
        if b_shape != target_shape {
            return Err(Error::BroadcastError {
                lhs: self.shape.clone(),
                rhs: target_shape.to_vec(),
            });
        }

        if self.shape == target_shape {
            return Ok(self.clone());
        }

        let b_strides = broadcast_strides(&self.shape, &self.strides, target_shape)?;
        let total = numel(target_shape);
        let mut out_data = vec![0.0; total];
        let src_data = self.as_slice();

        for (linear, slot) in out_data.iter_mut().enumerate() {
            let coords = linear_to_indices(linear, target_shape);
            let src_offset = crate::shape::indices_to_linear(&coords, &b_strides);
            *slot = src_data[src_offset];
        }

        Self::from_vec(out_data, target_shape)?.on(self.device)
    }

    pub fn contiguous(&self) -> Self {
        self.clone()
    }

    pub fn get(&self, indices: &[usize]) -> Result<f64> {
        if indices.len() != self.ndim() {
            return Err(Error::ShapeMismatch {
                expected: self.shape.clone(),
                got: indices.to_vec(),
            });
        }
        for (&idx, &len) in indices.iter().zip(self.shape.iter()) {
            if idx >= len {
                return Err(Error::OutOfBounds { index: idx, len });
            }
        }
        let linear = crate::shape::indices_to_linear(indices, &self.strides);
        Ok(self.as_slice()[linear])
    }

    pub fn set(&mut self, indices: &[usize], val: f64) -> Result<()> {
        if indices.len() != self.ndim() {
            return Err(Error::ShapeMismatch {
                expected: self.shape.clone(),
                got: indices.to_vec(),
            });
        }
        for (&idx, &len) in indices.iter().zip(self.shape.iter()) {
            if idx >= len {
                return Err(Error::OutOfBounds { index: idx, len });
            }
        }
        let linear = crate::shape::indices_to_linear(indices, &self.strides);
        let orig_dev = self.device;
        let mut vec = self.as_slice().to_vec();
        vec[linear] = val;
        *self = Self::from_vec(vec, &self.shape)?.on(orig_dev)?;
        Ok(())
    }

    pub fn slice(&self, axis: usize, start: usize, end: usize, step: usize) -> Result<Self> {
        validate_axis(axis, self.ndim())?;
        let dim_len = self.shape[axis];
        if start > dim_len || end > dim_len || step == 0 {
            return Err(Error::OutOfBounds {
                index: start.max(end),
                len: dim_len,
            });
        }
        let slice = Slice::with_step(start, end, step);
        let slice_len = slice.len();

        let mut new_shape = self.shape.clone();
        new_shape[axis] = slice_len;

        let out_numel = numel(&new_shape);
        let mut out_data = Vec::with_capacity(out_numel);
        let src_data = self.as_slice();

        for linear in 0..out_numel {
            let mut coords = linear_to_indices(linear, &new_shape);
            coords[axis] = start + coords[axis] * step;
            let src_offset = crate::shape::indices_to_linear(&coords, &self.strides);
            out_data.push(src_data[src_offset]);
        }

        Self::from_vec(out_data, &new_shape)?.on(self.device)
    }

    pub fn slice_range<R: RangeBounds<usize>>(&self, axis: usize, range: R) -> Result<Self> {
        validate_axis(axis, self.ndim())?;
        let slice = Slice::from_range(range, self.shape[axis])?;
        self.slice(axis, slice.start, slice.end, slice.step)
    }

    /// Selects a single sub-tensor at `index` along `axis` and squeezes `axis`.
    pub fn select(&self, axis: usize, index: usize) -> Result<Self> {
        validate_axis(axis, self.ndim())?;
        if index >= self.shape[axis] {
            return Err(Error::OutOfBounds {
                index,
                len: self.shape[axis],
            });
        }

        let sliced = self.slice(axis, index, index + 1, 1)?;
        sliced.squeeze(Some(axis))
    }

    pub fn index_select(&self, axis: usize, indices: &[usize]) -> Result<Self> {
        validate_axis(axis, self.ndim())?;
        let dim_len = self.shape[axis];
        for &idx in indices {
            if idx >= dim_len {
                return Err(Error::OutOfBounds {
                    index: idx,
                    len: dim_len,
                });
            }
        }

        let mut new_shape = self.shape.clone();
        new_shape[axis] = indices.len();

        let out_numel = numel(&new_shape);
        let mut out_data = Vec::with_capacity(out_numel);
        let src_data = self.as_slice();

        for linear in 0..out_numel {
            let mut coords = linear_to_indices(linear, &new_shape);
            let selected_idx = indices[coords[axis]];
            coords[axis] = selected_idx;
            let src_offset = crate::shape::indices_to_linear(&coords, &self.strides);
            out_data.push(src_data[src_offset]);
        }

        Self::from_vec(out_data, &new_shape)?.on(self.device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructors_and_device_rules() {
        let z = Tensor::zeros(&[2, 3]);
        assert_eq!(z.shape(), &[2, 3]);
        assert_eq!(z.numel(), 6);

        let o = Tensor::ones(&[3, 1]);
        assert_eq!(o.as_slice(), &[1.0, 1.0, 1.0]);

        let f = Tensor::full(&[2, 2], 42.0);
        assert_eq!(f.as_slice(), &[42.0, 42.0, 42.0, 42.0]);

        let s = Tensor::scalar(7.5);
        assert_eq!(s.ndim(), 0);
        assert_eq!(s.item().unwrap(), 7.5);

        let eye = Tensor::eye(3);
        assert_eq!(
            eye.as_slice(),
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        );

        let ar = Tensor::arange(0.0, 5.0, 1.5).unwrap();
        assert_eq!(ar.as_slice(), &[0.0, 1.5, 3.0, 4.5]);

        let lin = Tensor::linspace(0.0, 10.0, 5).unwrap();
        assert_eq!(lin.as_slice(), &[0.0, 2.5, 5.0, 7.5, 10.0]);

        let cpu_t = Tensor::ones(&[2, 2]).on(Device::Cpu).unwrap();
        assert_eq!(cpu_t.device(), Device::Cpu);
        assert!(!cpu_t.is_gpu_resident());

        assert!(Tensor::zeros(&[2, 2]).on(Device::gpu(999)).is_err());
    }

    #[test]
    fn random_generation_is_seeded() {
        let r1 = Tensor::rand(&[2, 3], Some(42));
        let r2 = Tensor::rand(&[2, 3], Some(42));
        assert_eq!(r1.as_slice(), r2.as_slice());

        let n1 = Tensor::randn(&[2, 3], Some(123));
        let n2 = Tensor::randn(&[2, 3], Some(123));
        assert_eq!(n1.as_slice(), n2.as_slice());
    }

    #[test]
    fn reshape_and_transpose() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let r = t.reshape(&[3, 2]).unwrap();
        assert_eq!(r.shape(), &[3, 2]);

        let tr = t.t().unwrap();
        assert_eq!(tr.shape(), &[3, 2]);
        assert_eq!(tr.as_slice(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

        let t3 = Tensor::from_vec((0..24).map(|x| x as f64).collect(), &[2, 3, 4]).unwrap();
        let p = t3.permute(&[1, 2, 0]).unwrap();
        assert_eq!(p.shape(), &[3, 4, 2]);
        assert_eq!(p.get(&[0, 0, 0]).unwrap(), t3.get(&[0, 0, 0]).unwrap());
        assert_eq!(p.get(&[1, 2, 0]).unwrap(), t3.get(&[0, 1, 2]).unwrap());
    }

    #[test]
    fn squeeze_unsqueeze_flatten() {
        let t = Tensor::ones(&[1, 3, 1, 4]);
        let s = t.squeeze(None).unwrap();
        assert_eq!(s.shape(), &[3, 4]);

        let s_dim = t.squeeze(Some(0)).unwrap();
        assert_eq!(s_dim.shape(), &[3, 1, 4]);

        let u = s.unsqueeze(1).unwrap();
        assert_eq!(u.shape(), &[3, 1, 4]);

        let flat = t.flatten().unwrap();
        assert_eq!(flat.shape(), &[12]);
    }

    #[test]
    fn indexing_and_slicing() {
        let mut t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        assert_eq!(t.get(&[0, 2]).unwrap(), 3.0);
        assert_eq!(t.get(&[1, 1]).unwrap(), 5.0);

        t.set(&[1, 1], 99.0).unwrap();
        assert_eq!(t.get(&[1, 1]).unwrap(), 99.0);

        assert!(t.get(&[2, 0]).is_err());
        assert!(t.set(&[0, 5], 1.0).is_err());

        let s = t.slice(1, 0, 2, 1).unwrap();
        assert_eq!(s.shape(), &[2, 2]);
        assert_eq!(s.as_slice(), &[1.0, 2.0, 4.0, 99.0]);

        let row0 = t.select(0, 0).unwrap();
        assert_eq!(row0.shape(), &[3]);
        assert_eq!(row0.as_slice(), &[1.0, 2.0, 3.0]);

        let gathered = t.index_select(1, &[2, 0]).unwrap();
        assert_eq!(gathered.shape(), &[2, 2]);
        assert_eq!(gathered.as_slice(), &[3.0, 1.0, 6.0, 4.0]);
    }

    #[test]
    fn broadcast_to_expansion() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0], &[1, 3]).unwrap();
        let b = a.broadcast_to(&[2, 3]).unwrap();
        assert_eq!(b.shape(), &[2, 3]);
        assert_eq!(b.as_slice(), &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
    }
}
