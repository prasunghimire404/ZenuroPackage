use std::sync::Arc;
use zenuro_core::{Error, Result};
use wgpu::util::DeviceExt;

pub struct GpuBuffer {
    pub(crate) device: Arc<wgpu::Device>,
    pub(crate) queue: Arc<wgpu::Queue>,
    pub(crate) buffer: wgpu::Buffer,
    pub(crate) len: usize,
}

impl GpuBuffer {
    pub fn from_slice(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        data: &[f32],
    ) -> Result<Self> {
        if data.is_empty() {
            return Err(Error::EmptyTensor);
        }
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zenuro_gpu_storage_init"),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        Ok(Self {
            device,
            queue,
            buffer,
            len: data.len(),
        })
    }

    pub fn zeros(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>, len: usize) -> Result<Self> {
        if len == 0 {
            return Err(Error::EmptyTensor);
        }
        let size = (len * std::mem::size_of::<f32>()) as wgpu::BufferAddress;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zenuro_gpu_storage_out"),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self {
            device,
            queue,
            buffer,
            len,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn to_vec(&self) -> Result<Vec<f32>> {
        let size = (self.len * std::mem::size_of::<f32>()) as wgpu::BufferAddress;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zenuro_gpu_staging_read"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("zenuro_gpu_readback_encoder"),
            });
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &staging, 0, size);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| Error::NumericalError(format!("GPU readback channel failed: {e}")))?
            .map_err(|e| Error::NumericalError(format!("GPU buffer map failed: {e}")))?;

        let view = slice.get_mapped_range();
        let data: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        staging.unmap();
        Ok(data)
    }
}
