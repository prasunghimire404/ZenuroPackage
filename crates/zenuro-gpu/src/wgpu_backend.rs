use crate::backend::Backend;
use crate::buffer::GpuBuffer;
use crate::shaders::{ELEMENTWISE_WGSL, MATMUL_WGSL, REDUCE_WGSL, SOFTMAX_WGSL};
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;
use zenuro_core::{Device, Error, Result};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct U32Params4 {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
}

pub struct WgpuBackend {
    pub gpu_index: usize,
    pub adapter_name: String,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    ew_pipeline: wgpu::ComputePipeline,
    reduce_pipeline: wgpu::ComputePipeline,
    matmul_pipeline: wgpu::ComputePipeline,
    softmax_pipeline: wgpu::ComputePipeline,
}

impl WgpuBackend {
    pub fn new(gpu_index: usize) -> Result<Self> {
        let instance = wgpu::Instance::default();
        let adapters: Vec<wgpu::Adapter> = instance
            .enumerate_adapters(wgpu::Backends::all())
            .into_iter()
            .filter(|a| a.get_info().device_type != wgpu::DeviceType::Cpu)
            .collect();

        let adapter =
            adapters
                .into_iter()
                .nth(gpu_index)
                .ok_or_else(|| Error::DeviceUnavailable {
                    device: Device::Gpu(gpu_index),
                    reason: format!("GPU adapter index {gpu_index} not found"),
                })?;
        let adapter_name = adapter.get_info().name;

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("zenuro_gpu_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| Error::DeviceUnavailable {
            device: Device::Gpu(gpu_index),
            reason: format!("failed to request wgpu device: {e}"),
        })?;

        let device = Arc::new(device);
        let queue = Arc::new(queue);

        let ew_pipeline = create_pipeline(&device, "elementwise", ELEMENTWISE_WGSL);
        let reduce_pipeline = create_pipeline(&device, "reduce", REDUCE_WGSL);
        let matmul_pipeline = create_pipeline(&device, "matmul", MATMUL_WGSL);
        let softmax_pipeline = create_pipeline(&device, "softmax", SOFTMAX_WGSL);

        Ok(Self {
            gpu_index,
            adapter_name,
            device,
            queue,
            ew_pipeline,
            reduce_pipeline,
            matmul_pipeline,
            softmax_pipeline,
        })
    }

    pub fn upload(&self, data: &[f32]) -> Result<GpuBuffer> {
        GpuBuffer::from_slice(self.device.clone(), self.queue.clone(), data)
    }

    pub fn alloc_zeros(&self, len: usize) -> Result<GpuBuffer> {
        GpuBuffer::zeros(self.device.clone(), self.queue.clone(), len)
    }

    pub fn elementwise_buf(&self, a: &GpuBuffer, b: &GpuBuffer, op: u32) -> Result<GpuBuffer> {
        if a.len() != b.len() {
            return Err(Error::ShapeMismatch {
                expected: vec![a.len()],
                got: vec![b.len()],
            });
        }
        let out = self.alloc_zeros(a.len())?;
        let params = U32Params4 {
            a: a.len() as u32,
            b: op,
            c: 0,
            d: 0,
        };
        let uniform = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ew_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ew_bg"),
            layout: &self.ew_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        let wg = (a.len() as u32).div_ceil(256);
        self.dispatch(&self.ew_pipeline, &bg, wg, 1, 1);
        Ok(out)
    }

    pub fn reduce_buf(&self, input: &GpuBuffer, op: u32) -> Result<f32> {
        let mut current = self.reduce_pass(input, op)?;
        while current.len() > 1 {
            current = self.reduce_pass(&current, op)?;
        }
        let res = current.to_vec()?;
        Ok(res[0])
    }

    fn reduce_pass(&self, input: &GpuBuffer, op: u32) -> Result<GpuBuffer> {
        let wg = (input.len() as u32).div_ceil(256);
        let out = self.alloc_zeros(wg as usize)?;
        let params = U32Params4 {
            a: input.len() as u32,
            b: op,
            c: 0,
            d: 0,
        };
        let uniform = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("reduce_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("reduce_bg"),
            layout: &self.reduce_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        self.dispatch(&self.reduce_pipeline, &bg, wg, 1, 1);
        Ok(out)
    }

    pub fn matmul_buf(
        &self,
        a: &GpuBuffer,
        b: &GpuBuffer,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<GpuBuffer> {
        if a.len() != m * k {
            return Err(Error::ShapeMismatch {
                expected: vec![m, k],
                got: vec![a.len()],
            });
        }
        if b.len() != k * n {
            return Err(Error::ShapeMismatch {
                expected: vec![k, n],
                got: vec![b.len()],
            });
        }
        let out = self.alloc_zeros(m * n)?;
        let params = U32Params4 {
            a: m as u32,
            b: k as u32,
            c: n as u32,
            d: 0,
        };
        let uniform = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("matmul_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("matmul_bg"),
            layout: &self.matmul_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        let wg_x = (n as u32).div_ceil(16);
        let wg_y = (m as u32).div_ceil(16);
        self.dispatch(&self.matmul_pipeline, &bg, wg_x, wg_y, 1);
        Ok(out)
    }

    pub fn softmax_buf(&self, input: &GpuBuffer, rows: usize, cols: usize) -> Result<GpuBuffer> {
        if rows == 0 || cols == 0 {
            return Err(Error::EmptyTensor);
        }
        if input.len() != rows * cols {
            return Err(Error::ShapeMismatch {
                expected: vec![rows, cols],
                got: vec![input.len()],
            });
        }
        let out = self.alloc_zeros(rows * cols)?;
        let params = U32Params4 {
            a: rows as u32,
            b: cols as u32,
            c: 0,
            d: 0,
        };
        let uniform = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("softmax_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("softmax_bg"),
            layout: &self.softmax_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        let wg = (rows as u32).div_ceil(64);
        self.dispatch(&self.softmax_pipeline, &bg, wg, 1, 1);
        Ok(out)
    }

    fn dispatch(
        &self,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        x: u32,
        y: u32,
        z: u32,
    ) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("zenuro_gpu_compute"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("zenuro_gpu_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(x, y, z);
        }
        self.queue.submit(Some(encoder.finish()));
        self.device.poll(wgpu::Maintain::Wait);
    }
}

impl Backend for WgpuBackend {
    fn name(&self) -> &str {
        &self.adapter_name
    }

    fn add(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        let ba = self.upload(a)?;
        let bb = self.upload(b)?;
        self.elementwise_buf(&ba, &bb, 0)?.to_vec()
    }

    fn sub(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        let ba = self.upload(a)?;
        let bb = self.upload(b)?;
        self.elementwise_buf(&ba, &bb, 1)?.to_vec()
    }

    fn mul(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        let ba = self.upload(a)?;
        let bb = self.upload(b)?;
        self.elementwise_buf(&ba, &bb, 2)?.to_vec()
    }

    fn div(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        let ba = self.upload(a)?;
        let bb = self.upload(b)?;
        self.elementwise_buf(&ba, &bb, 3)?.to_vec()
    }

    fn sum(&self, a: &[f32]) -> Result<f32> {
        let ba = self.upload(a)?;
        self.reduce_buf(&ba, 0)
    }

    fn max(&self, a: &[f32]) -> Result<f32> {
        let ba = self.upload(a)?;
        self.reduce_buf(&ba, 1)
    }

    fn matmul(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
        let ba = self.upload(a)?;
        let bb = self.upload(b)?;
        self.matmul_buf(&ba, &bb, m, k, n)?.to_vec()
    }

    fn softmax(&self, a: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
        let ba = self.upload(a)?;
        self.softmax_buf(&ba, rows, cols)?.to_vec()
    }
}

fn create_pipeline(device: &wgpu::Device, label: &str, wgsl: &str) -> wgpu::ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CpuBackend;
    use zenuro_core::Tolerance;

    #[test]
    fn gpu_ops_match_cpu_reference() {
        let gpu = match WgpuBackend::new(0) {
            Ok(backend) => {
                eprintln!(
                    "[zenuro-gpu] running parity check on adapter: {}",
                    backend.adapter_name
                );
                backend
            }
            Err(err) => {
                eprintln!("[SKIP] gpu_ops_match_cpu_reference: {err}");
                return;
            }
        };
        let cpu = CpuBackend::new();
        let tol = Tolerance::F32_DEFAULT;

        let n = 1024usize;
        let a: Vec<f32> = (0..n).map(|i| ((i % 17) as f32) * 0.25 - 2.0).collect();
        let b: Vec<f32> = (0..n).map(|i| ((i % 13) as f32) * 0.3 + 0.5).collect();

        for (op_name, g_res, c_res) in [
            ("add", gpu.add(&a, &b).unwrap(), cpu.add(&a, &b).unwrap()),
            ("sub", gpu.sub(&a, &b).unwrap(), cpu.sub(&a, &b).unwrap()),
            ("mul", gpu.mul(&a, &b).unwrap(), cpu.mul(&a, &b).unwrap()),
            ("div", gpu.div(&a, &b).unwrap(), cpu.div(&a, &b).unwrap()),
        ] {
            for (i, (&gv, &cv)) in g_res.iter().zip(c_res.iter()).enumerate() {
                assert!(
                    tol.is_close(gv as f64, cv as f64),
                    "{op_name} mismatch at {i}: gpu={gv}, cpu={cv}"
                );
            }
        }

        let g_sum = gpu.sum(&a).unwrap();
        let c_sum = cpu.sum(&a).unwrap();
        assert!(tol.is_close(g_sum as f64, c_sum as f64));

        let g_max = gpu.max(&a).unwrap();
        let c_max = cpu.max(&a).unwrap();
        assert!(tol.is_close(g_max as f64, c_max as f64));

        let (m, k, nn) = (32, 24, 20);
        let ma: Vec<f32> = (0..m * k).map(|i| ((i % 11) as f32) * 0.1 - 0.5).collect();
        let mb: Vec<f32> = (0..k * nn).map(|i| ((i % 9) as f32) * 0.12 - 0.4).collect();
        let g_mm = gpu.matmul(&ma, &mb, m, k, nn).unwrap();
        let c_mm = cpu.matmul(&ma, &mb, m, k, nn).unwrap();
        for (i, (&gv, &cv)) in g_mm.iter().zip(c_mm.iter()).enumerate() {
            assert!(
                tol.is_close(gv as f64, cv as f64),
                "matmul mismatch at {i}: gpu={gv}, cpu={cv}"
            );
        }

        let sm_in: Vec<f32> = (0..64).map(|i| (i as f32) * 0.1 - 3.0).collect();
        let g_sm = gpu.softmax(&sm_in, 8, 8).unwrap();
        let c_sm = cpu.softmax(&sm_in, 8, 8).unwrap();
        for (i, (&gv, &cv)) in g_sm.iter().zip(c_sm.iter()).enumerate() {
            assert!(
                tol.is_close(gv as f64, cv as f64),
                "softmax mismatch at {i}: gpu={gv}, cpu={cv}"
            );
        }
    }
}
