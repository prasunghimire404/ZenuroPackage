use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Device {
    #[default]
    Auto,
    Cpu,
    Gpu(usize),
}

impl Device {
    #[inline]
    pub const fn gpu(index: usize) -> Self {
        Self::Gpu(index)
    }

    #[inline]
    pub const fn is_auto(&self) -> bool {
        matches!(self, Self::Auto)
    }

    #[inline]
    pub const fn is_cpu(&self) -> bool {
        matches!(self, Self::Cpu)
    }

    #[inline]
    pub const fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu(_))
    }

    #[inline]
    pub const fn gpu_index(&self) -> Option<usize> {
        match self {
            Self::Gpu(idx) => Some(*idx),
            _ => None,
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => write!(f, "auto"),
            Self::Cpu => write!(f, "cpu"),
            Self::Gpu(idx) => write!(f, "gpu:{idx}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_auto() {
        assert_eq!(Device::default(), Device::Auto);
        assert!(Device::Auto.is_auto());
    }

    #[test]
    fn helpers_and_display() {
        let cpu = Device::Cpu;
        let gpu = Device::gpu(0);

        assert!(cpu.is_cpu());
        assert!(!cpu.is_gpu());
        assert_eq!(cpu.to_string(), "cpu");

        assert!(gpu.is_gpu());
        assert_eq!(gpu.gpu_index(), Some(0));
        assert_eq!(gpu.to_string(), "gpu:0");
    }
}
