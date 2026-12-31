use std::collections::HashMap;
use std::env;
use std::sync::{Arc, Mutex, OnceLock};
use zenuro_core::{Device, Error, Result};
use zenuro_gpu::WgpuBackend;

/// Information about a detected compute device on this machine.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub device: Device,
    pub name: String,
    pub backend: String,
}

static DETECTED_DEVICES: OnceLock<Vec<DeviceInfo>> = OnceLock::new();
static GPU_BACKENDS: OnceLock<Mutex<HashMap<usize, Arc<WgpuBackend>>>> = OnceLock::new();

/// Probes the system for available compute devices (`Cpu` + any hardware GPUs).
pub fn available_devices() -> &'static [DeviceInfo] {
    DETECTED_DEVICES.get_or_init(|| {
        let mut list = vec![DeviceInfo {
            device: Device::Cpu,
            name: "Host CPU".to_string(),
            backend: "cpu".to_string(),
        }];

        let instance = wgpu::Instance::default();
        let adapters = instance.enumerate_adapters(wgpu::Backends::all());

        let mut gpu_idx = 0;
        for adapter in adapters {
            let info = adapter.get_info();
            if info.device_type != wgpu::DeviceType::Cpu {
                list.push(DeviceInfo {
                    device: Device::Gpu(gpu_idx),
                    name: info.name,
                    backend: format!("{:?}", info.backend),
                });
                gpu_idx += 1;
            }
        }

        list
    })
}

/// Returns a cached [`WgpuBackend`] instance for hardware GPU `index`.
pub fn gpu_backend(index: usize) -> Result<Arc<WgpuBackend>> {
    let cache = GPU_BACKENDS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache
        .lock()
        .map_err(|_| Error::InvalidConfig("GPU backend cache lock poisoned".into()))?;
    if let Some(existing) = guard.get(&index) {
        return Ok(Arc::clone(existing));
    }
    let backend = Arc::new(WgpuBackend::new(index)?);
    guard.insert(index, Arc::clone(&backend));
    Ok(backend)
}

fn env_device_override() -> Option<Device> {
    let val = env::var("ZENURO_DEVICE").ok()?;
    let val = val.trim().to_ascii_lowercase();
    match val.as_str() {
        "auto" => Some(Device::Auto),
        "cpu" => Some(Device::Cpu),
        s if s.starts_with("gpu:") => s[4..].parse::<usize>().ok().map(Device::Gpu),
        s if s.starts_with("gpu") => s[3..].parse::<usize>().ok().map(Device::Gpu),
        _ => None,
    }
}

/// Resolves a requested [`Device`] according to Zenuro's device selection rules.
///
/// Honors `ZENURO_DEVICE` (`cpu`, `gpu:0`, `auto`); defaults `Device::Auto` to `Device::Cpu`
/// unless `ZENURO_DEVICE` explicitly selects a GPU, keeping `f64` autograd exact by default.
pub fn resolve_device(requested: Device) -> Result<Device> {
    let env_override = env_device_override();
    let effective = if requested.is_auto() {
        env_override.unwrap_or(Device::Cpu)
    } else {
        requested
    };

    let available = available_devices();
    let has_device = |target: Device| available.iter().any(|d| d.device == target);

    match effective {
        Device::Auto => {
            if has_device(Device::Gpu(0)) {
                Ok(Device::Gpu(0))
            } else {
                Ok(Device::Cpu)
            }
        }
        Device::Cpu => Ok(Device::Cpu),
        Device::Gpu(idx) => {
            if has_device(Device::Gpu(idx)) {
                Ok(Device::Gpu(idx))
            } else {
                Err(Error::DeviceUnavailable {
                    device: Device::Gpu(idx),
                    reason: format!(
                        "GPU index {idx} not found (available: {:?})",
                        available.iter().map(|d| d.device).collect::<Vec<_>>()
                    ),
                })
            }
        }
    }
}
