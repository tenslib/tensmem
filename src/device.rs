//! # Devices
//!
//! Names for the places memory can live (the CPU's RAM, or one particular GPU) and a way to list
//! them.
//!
//! A *device* here means one pool of memory that a backend manages: "the CPU" is one device, and each
//! GPU is another. A device is written `cpu` or `<kind>:<ordinal>`, for example `cuda:0` for the
//! first NVIDIA GPU, which is the form PyTorch uses.
//!
//! This module only names and describes devices. Allocating on them is the job of
//! [`backend`](crate::backend).

use std::fmt;
use std::str::FromStr;

use crate::error::MemError;

/// The kind of memory a device has, which decides which backend manages it.
///
/// [`Cpu`](DeviceKind::Cpu) always has a backend, and [`Cuda`](DeviceKind::Cuda) has one in a build
/// with the `cuda` feature. The name `cuda:0` parses in every build, so that a user who asks for a
/// GPU gets "not available in this build" instead of "unknown device". Other GPU vendors (ROCm, Metal, Vulkan) are added as new
/// variants with their own backend module; nothing else in tensmem has to change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DeviceKind {
    /// Ordinary system RAM, used by the CPU.
    Cpu,
    /// The memory of an NVIDIA GPU, used through the CUDA driver.
    Cuda,
    /// An Apple GPU, through Metal: on Apple silicon it shares the Mac's memory with the CPU.
    Metal,
}

impl DeviceKind {
    /// The lower-case name used in device strings: `"cpu"`, `"cuda"` or `"metal"`.
    pub fn name(self) -> &'static str {
        match self {
            DeviceKind::Cpu => "cpu",
            DeviceKind::Cuda => "cuda",
            DeviceKind::Metal => "metal",
        }
    }
}

/// One device: a kind plus an ordinal that tells devices of the same kind apart.
///
/// The CPU is always ordinal 0. GPU ordinals are the CUDA driver's own numbering, as every CUDA program sees it:
/// the fastest GPU first unless the environment says otherwise (`CUDA_DEVICE_ORDER=PCI_BUS_ID` gives the order of
/// `nvidia-smi`), and only the GPUs `CUDA_VISIBLE_DEVICES` lets through.
///
/// # Examples
///
/// ```
/// use tensmem::device::{DeviceId, DeviceKind};
///
/// let gpu: DeviceId = "cuda:1".parse().unwrap();
/// assert_eq!(gpu.kind(), DeviceKind::Cuda);
/// assert_eq!(gpu.ordinal(), 1);
/// assert_eq!(gpu.to_string(), "cuda:1");
/// assert_eq!(DeviceId::CPU.to_string(), "cpu");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceId {
    kind: DeviceKind,
    ordinal: u32,
}

impl DeviceId {
    /// The CPU's memory. There is only one; NUMA nodes are not told apart.
    pub const CPU: DeviceId = DeviceId { kind: DeviceKind::Cpu, ordinal: 0 };

    /// A device of the given kind and ordinal.
    ///
    /// No check is made that the device exists; see [`list_devices`] for that.
    pub const fn new(kind: DeviceKind, ordinal: u32) -> Self {
        DeviceId { kind, ordinal }
    }

    /// The kind of memory this device has.
    pub const fn kind(self) -> DeviceKind {
        self.kind
    }

    /// The position of this device among devices of its kind, counting from 0.
    pub const fn ordinal(self) -> u32 {
        self.ordinal
    }

    /// True if this is CPU memory, which the program can read and write directly.
    pub const fn is_host(self) -> bool {
        matches!(self.kind, DeviceKind::Cpu)
    }
}

impl fmt::Display for DeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            // The CPU is written without an ordinal, because there is only ever one.
            DeviceKind::Cpu => f.write_str("cpu"),
            kind => write!(f, "{}:{}", kind.name(), self.ordinal),
        }
    }
}

impl FromStr for DeviceId {
    type Err = MemError;

    /// Parses `cpu`, `cpu:0`, `cuda` (meaning `cuda:0`), `cuda:<n>`, `metal` or `metal:<n>`. Case is ignored.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let lower = text.trim().to_ascii_lowercase();
        let (kind_text, ordinal_text) = match lower.split_once(':') {
            Some((kind, ordinal)) => (kind, Some(ordinal)),
            None => (lower.as_str(), None),
        };
        let kind = match kind_text {
            "cpu" => DeviceKind::Cpu,
            "cuda" => DeviceKind::Cuda,
            "metal" => DeviceKind::Metal,
            _ => return Err(MemError::BadDeviceName(text.to_string())),
        };
        let ordinal = match ordinal_text {
            None => 0,
            Some(digits) => digits.parse::<u32>().map_err(|_| MemError::BadDeviceName(text.to_string()))?,
        };
        if kind == DeviceKind::Cpu && ordinal != 0 {
            return Err(MemError::BadDeviceName(text.to_string()));
        }
        Ok(DeviceId { kind, ordinal })
    }
}

/// What is known about one device, for showing to a user and for deciding where weights go.
///
/// Fields are `None` when the information could not be read; for example, free RAM is only read on
/// Linux at present.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DeviceInfo {
    /// Which device this describes.
    pub id: DeviceId,
    /// A human-readable name, such as the GPU model.
    pub name: String,
    /// Total memory of the device, in bytes.
    pub total_bytes: Option<u64>,
    /// Memory the device reports as free right now, in bytes. This changes as other programs run, so
    /// treat it as a hint and check again before a large allocation. Under a [`DeviceInfo::limit`], what is
    /// available within that limit when that is less.
    pub free_bytes: Option<u64>,
    /// A limit on what this process may use that is lower than the device's memory: for the CPU, the memory
    /// limit of the container (Linux control group) the process runs in. `None` when there is none.
    pub limit: Option<MemoryLimit>,
    /// For CUDA devices, the compute capability as (major, minor), for example (8, 9) for an RTX 4090.
    /// It decides which GPU instructions the kernels may use. `None` for the CPU.
    pub compute_capability: Option<(u32, u32)>,
    /// For CUDA devices, the number of multiprocessors (SMs), which run blocks of threads side by side:
    /// a launch needs a few blocks per multiprocessor to keep the GPU busy. `None` for the CPU.
    pub multiprocessors: Option<u32>,
    /// For CUDA devices, the multiprocessors' highest clock, in kHz. `None` for the CPU.
    pub clock_khz: Option<u32>,
    /// For CUDA devices, the memory's theoretical bandwidth in bytes a second: the memory clock the driver
    /// reports, twice a cycle (double data rate), times the bus width. What kernels reach is less; it is a
    /// fact to scale measured rates by, not a measurement. `None` for the CPU, or where the driver does not
    /// say.
    pub memory_bandwidth: Option<u64>,
}

/// A limit on the memory this process may use, lower than the device's own ([`DeviceInfo::limit`]).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct MemoryLimit {
    /// The limit, in bytes.
    pub bytes: u64,
    /// What sets it, in words for a user: "the container's memory limit (/sys/fs/cgroup/memory.max)".
    pub what: String,
}

/// Lists the devices this build of tensmem can use.
///
/// The CPU is always first. NVIDIA GPUs follow, in ordinal order, in a build with the `cuda` feature
/// on a machine whose driver reports any. A missing driver is not an error here: the list is then
/// the CPU alone.
pub fn list_devices() -> Vec<DeviceInfo> {
    use crate::backend::MemoryBackend;
    #[allow(unused_mut)]
    let mut devices = vec![crate::backend::cpu::CpuBackend::new().info()];
    #[cfg(feature = "cuda")]
    devices.extend(crate::backend::cuda::list());
    devices
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_prints_device_names() {
        assert_eq!("cpu".parse::<DeviceId>().unwrap(), DeviceId::CPU);
        assert_eq!("CPU:0".parse::<DeviceId>().unwrap(), DeviceId::CPU);
        assert_eq!("cuda".parse::<DeviceId>().unwrap(), DeviceId::new(DeviceKind::Cuda, 0));
        assert_eq!("Metal:0".parse::<DeviceId>().unwrap(), DeviceId::new(DeviceKind::Metal, 0));
        assert_eq!(DeviceId::new(DeviceKind::Metal, 0).to_string(), "metal:0");
        assert_eq!("cuda:3".parse::<DeviceId>().unwrap().to_string(), "cuda:3");
    }

    #[test]
    fn rejects_bad_device_names() {
        for bad in ["gpu", "cuda:", "cuda:x", "cpu:1", "cuda:-1", ""] {
            assert!(bad.parse::<DeviceId>().is_err(), "{bad:?} should not parse");
        }
    }

    #[test]
    fn cpu_is_listed_first() {
        assert_eq!(list_devices()[0].id, DeviceId::CPU);
    }
}
