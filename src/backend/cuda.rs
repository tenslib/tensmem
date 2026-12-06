//! # NVIDIA GPUs (the `cuda` feature)
//!
//! The memory of NVIDIA GPUs, as [`Buffer`]s and through [`MemoryBackend`] like every other device's. The GPU
//! itself (the driver, its memory, copies, queues and kernels) is tensmath-cuda's [`tensmath_cuda::driver`];
//! this module puts its memory behind tensmem's interface:
//!
//! ```text
//!   CudaBackend::open(0) --> CudaBackend --> tensmath_cuda::Device      (the driver, opened at run time)
//!   backend_for(cuda:0)  --> the same, as a dyn MemoryBackend
//!   CudaBackend::allocate --> Buffer holding a tensmath_cuda::GpuBuffer (Buffer::gpu gives it back)
//!   list_devices() --> the GPUs' tensmath_cuda::GpuInfo as DeviceInfo
//! ```
//!
//! Code that works on the GPU itself (kernels, streams, page-locking) uses tensmath-cuda's types directly
//! ([`CudaBackend::gpu`] gives the GPU; the crate is re-exported as `tensmem::tensmath_cuda`, so the versions always
//! match); code that only moves bytes to and from devices can stay with [`Buffer`] and [`MemoryBackend`].
//!
//! Building needs no CUDA toolkit and running needs no GPU: tensmath-cuda opens the driver's library at run
//! time, and where it is missing there is no `cuda:N` device ([`unavailable_reason`] says why).

use std::any::Any;

use tensmath_cuda::{Device, GpuBuffer, GpuInfo};

use crate::backend::{MemoryBackend, expect_device};
use crate::buffer::{Allocation, Buffer};
use crate::device::{DeviceId, DeviceInfo, DeviceKind};
use crate::error::{MemError, Result};

pub use tensmath_cuda::driver::unavailable_reason;

/// `cuda:<ordinal>`.
fn device_id(ordinal: u32) -> DeviceId {
    DeviceId::new(DeviceKind::Cuda, ordinal)
}

/// The NVIDIA GPUs the driver reports, in ordinal order; empty where there is no driver or no GPU.
pub(crate) fn list() -> Vec<DeviceInfo> {
    tensmath_cuda::driver::list().into_iter().map(device_info).collect()
}

/// What the driver reports of a GPU, as tensmem describes devices.
fn device_info(info: GpuInfo) -> DeviceInfo {
    DeviceInfo {
        id: device_id(info.ordinal),
        name: info.name,
        total_bytes: info.total_bytes,
        free_bytes: info.free_bytes,
        limit: None,
        compute_capability: info.compute_capability,
        multiprocessors: info.multiprocessors,
        clock_khz: info.clock_khz,
        memory_bandwidth: info.memory_bandwidth,
    }
}

/// The backend of one NVIDIA GPU's memory: a [`tensmath_cuda::Device`] behind [`MemoryBackend`].
///
/// Cloning is cheap and gives another handle on the same GPU.
#[derive(Debug, Clone)]
pub struct CudaBackend {
    device: Device,
}

impl CudaBackend {
    /// The backend of GPU `ordinal` (`cuda:<ordinal>`).
    ///
    /// # Errors
    ///
    /// [`MemError::DeviceUnavailable`], with the reason, if the driver's library cannot be loaded, does not start,
    /// or has no such GPU.
    pub fn open(ordinal: u32) -> Result<CudaBackend> {
        Ok(CudaBackend { device: Device::open(ordinal)? })
    }

    /// The GPU itself, for what tensmem does not cover: kernels, streams, page-locking host memory.
    pub fn gpu(&self) -> &Device {
        &self.device
    }

    /// The GPU memory inside `buffer`, which must be this GPU's.
    fn memory<'b>(&self, buffer: &'b Buffer) -> Result<&'b GpuBuffer> {
        expect_device(buffer, self.device())?;
        buffer.gpu().ok_or(MemError::DeviceMismatch { expected: self.device(), found: buffer.device() })
    }

    /// The mutable form of `memory`.
    fn memory_mut<'b>(&self, buffer: &'b mut Buffer) -> Result<&'b mut GpuBuffer> {
        let device = self.device();
        expect_device(buffer, device)?;
        let found = buffer.device();
        buffer.gpu_mut().ok_or(MemError::DeviceMismatch { expected: device, found })
    }
}

impl crate::backend::sealed::Sealed for CudaBackend {}

impl MemoryBackend for CudaBackend {
    fn device(&self) -> DeviceId {
        device_id(self.device.ordinal())
    }

    fn info(&self) -> DeviceInfo {
        device_info(self.device.info())
    }

    fn allocate(&self, len: usize) -> Result<Buffer> {
        Ok(Buffer::from_allocation(Box::new(self.device.allocate(len)?)))
    }

    fn allocate_zeroed(&self, len: usize) -> Result<Buffer> {
        Ok(Buffer::from_allocation(Box::new(self.device.allocate_zeroed(len)?)))
    }

    fn upload(&self, src: &[u8], dst: &mut Buffer, dst_offset: usize) -> Result<()> {
        Ok(self.device.upload(src, self.memory_mut(dst)?, dst_offset)?)
    }

    fn download(&self, src: &Buffer, src_offset: usize, dst: &mut [u8]) -> Result<()> {
        Ok(self.device.download(self.memory(src)?, src_offset, dst)?)
    }

    fn copy(&self, src: &Buffer, src_offset: usize, dst: &mut Buffer, dst_offset: usize, len: usize) -> Result<()> {
        Ok(self.device.copy(self.memory(src)?, src_offset, self.memory_mut(dst)?, dst_offset, len)?)
    }

    fn fill_zero(&self, dst: &mut Buffer, offset: usize, len: usize) -> Result<()> {
        Ok(self.device.fill_zero(self.memory_mut(dst)?, offset, len)?)
    }

    fn synchronize(&self) -> Result<()> {
        Ok(self.device.synchronize()?)
    }
}

/// GPU memory is one more kind of [`Buffer`]: not readable by the CPU, always writable.
impl Allocation for GpuBuffer {
    fn device(&self) -> DeviceId {
        device_id(self.ordinal())
    }

    fn len(&self) -> usize {
        GpuBuffer::len(self)
    }

    fn host_bytes(&self) -> Option<&[u8]> {
        None
    }

    fn host_bytes_mut(&mut self) -> Option<&mut [u8]> {
        None
    }

    fn is_writable(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Buffer {
    /// The GPU memory this buffer holds, if it is a GPU's: to hand to tensmath-cuda's kernels and copies.
    pub fn gpu(&self) -> Option<&GpuBuffer> {
        self.allocation().as_any().downcast_ref()
    }

    /// The mutable form of [`Buffer::gpu`].
    pub fn gpu_mut(&mut self) -> Option<&mut GpuBuffer> {
        self.allocation_mut().as_any_mut().downcast_mut()
    }
}

/// tensmath-cuda's errors in tensmem's words: the same failure, the GPU named as a device (`cuda:0`).
impl From<tensmath_cuda::Error> for MemError {
    fn from(error: tensmath_cuda::Error) -> Self {
        use tensmath_cuda::Error as E;
        match error {
            E::Unavailable { ordinal, reason } => MemError::DeviceUnavailable { device: device_id(ordinal), reason },
            E::OutOfMemory { ordinal, requested } => MemError::OutOfMemory { device: device_id(ordinal), requested },
            E::BudgetExceeded { ordinal, requested, available } => {
                MemError::BudgetExceeded { device: device_id(ordinal), requested, available }
            }
            E::OutOfBounds { offset, len, size } => MemError::OutOfBounds { offset, len, size },
            E::WrongDevice { expected, found } => {
                MemError::DeviceMismatch { expected: device_id(expected), found: device_id(found) }
            }
            E::Driver { ordinal, call, message } => MemError::Driver { device: device_id(ordinal), call, message },
            // A call the GPU does not take (a NUL byte in a kernel's name, too much shared memory), and any error
            // tensmath-cuda gains later, in its own words.
            other => MemError::Unsupported(other.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;

    /// The first GPU's backend, or `None` (with a note) on a machine without one.
    fn gpu() -> Option<CudaBackend> {
        CudaBackend::open(0).inspect_err(|error| eprintln!("skipped, no GPU: {error}")).ok()
    }

    #[test]
    fn gpu_memory_is_a_buffer_like_any_other() {
        let Some(gpu) = gpu() else { return };
        let bytes: Vec<u8> = (0..1000u32).map(|i| (i * 7 % 251) as u8).collect();
        let mut buffer = gpu.allocate(bytes.len()).unwrap();
        assert_eq!((buffer.device(), buffer.len()), (gpu.device(), 1000));
        assert!(buffer.as_host_slice().is_none(), "GPU memory is not readable as a slice");
        assert_eq!(buffer.gpu().unwrap().len(), 1000);
        gpu.upload(&bytes, &mut buffer, 0).unwrap();
        let mut copy = gpu.allocate_zeroed(bytes.len()).unwrap();
        gpu.copy(&buffer, 10, &mut copy, 0, 990).unwrap();
        gpu.fill_zero(&mut copy, 0, 2).unwrap();
        let mut back = vec![0u8; 1000];
        gpu.download(&copy, 0, &mut back).unwrap();
        assert_eq!(back[2..990], bytes[12..]);
        assert_eq!((back[0], back[1], back[999]), (0, 0, 0));
        // tensmath-cuda's errors in tensmem's words.
        assert!(matches!(gpu.upload(&[0; 1001], &mut buffer, 0), Err(MemError::OutOfBounds { .. })));
        assert!(matches!(gpu.allocate(1 << 46), Err(MemError::OutOfMemory { requested, .. }) if requested == 1 << 46));
        let error = CudaBackend::open(4096).unwrap_err();
        assert!(matches!(error, MemError::DeviceUnavailable { .. }) && error.to_string().contains("cuda:0"), "{error}");
        gpu.synchronize().unwrap();
    }

    #[test]
    fn devices_of_the_other_kind_are_refused() {
        let Some(gpu) = gpu() else { return };
        let cpu = CpuBackend::new();
        let (mut host, mut device) = (cpu.allocate(16).unwrap(), gpu.allocate(16).unwrap());
        assert!(matches!(gpu.upload(&[0; 4], &mut host, 0), Err(MemError::DeviceMismatch { .. })));
        assert!(matches!(cpu.upload(&[0; 4], &mut device, 0), Err(MemError::DeviceMismatch { .. })));
        assert!(host.gpu().is_none());
    }

    #[test]
    fn the_gpus_are_listed_after_the_cpu() {
        let Some(gpu) = gpu() else { return };
        let devices = crate::device::list_devices();
        assert_eq!(devices[1].id, gpu.device());
        assert!(devices[1].total_bytes.is_some_and(|t| t > 0) && devices[1].multiprocessors.is_some());
        assert!(unavailable_reason().is_none());
    }
}
