//! # Memory backends
//!
//! A *backend* manages the memory of one device. It allocates [`Buffer`]s there and copies bytes
//! into, out of, and within them. There is one backend type per device kind:
//!
//! | device kind | backend | status |
//! |---|---|---|
//! | `cpu` | [`cpu::CpuBackend`] | available |
//! | `cuda:N` | `cuda::CudaBackend` (tensmath-cuda's GPU memory) | available with the `cuda` feature |
//!
//! A program asks [`backend_for`] for the backend of a device, and works through the [`MemoryBackend`] trait from
//! then on. The trait is sealed: this crate's backends implement it, and no others can. Another kind of GPU is
//! supported by adding a module here that implements the trait, with its arm in `backend_for`.
//!
//! Backends only move bytes. They do not compute. The GPU itself, with its kernels, streams and the driver, is
//! tensmath-cuda's; the `cuda` backend puts its memory behind the same interface as the CPU's.

// May hold `unsafe` code (the crate denies it elsewhere; see the crate docs, "Unsafe code").
#[allow(unsafe_code)]
pub mod cpu;
#[cfg(feature = "cuda")]
pub mod cuda;

use std::fmt;
use std::sync::Arc;

use crate::buffer::Buffer;
use crate::device::{DeviceId, DeviceInfo, DeviceKind};
use crate::error::{MemError, Result};

/// The operations every device's memory supports.
///
/// Offsets and lengths are in bytes. Every method checks its ranges and returns
/// [`MemError::OutOfBounds`] instead of panicking. A buffer passed to a backend must be on that
/// backend's device, or the method returns [`MemError::DeviceMismatch`].
///
/// Every copy has finished by the time its method returns, on the CPU and on a GPU.
/// [`synchronize`](MemoryBackend::synchronize) waits for other work queued on a GPU (kernels started through the
/// GPU library itself); on the CPU it has nothing to wait for.
///
/// The trait is sealed: only this crate's backends implement it, so methods can be added without breaking users.
pub trait MemoryBackend: sealed::Sealed + Send + Sync + fmt::Debug {
    /// The device this backend manages.
    fn device(&self) -> DeviceId;

    /// A description of the device, including free memory where the backend can read it.
    fn info(&self) -> DeviceInfo;

    /// Allocates `len` bytes. The contents are unspecified: do not rely on them before writing.
    ///
    /// # Errors
    ///
    /// [`MemError::OutOfMemory`] if the device cannot provide the memory, and
    /// [`MemError::InvalidLayout`] if `len` is too large to describe.
    fn allocate(&self, len: usize) -> Result<Buffer>;

    /// Allocates `len` bytes, all zero.
    ///
    /// # Errors
    ///
    /// As for [`allocate`](MemoryBackend::allocate).
    fn allocate_zeroed(&self, len: usize) -> Result<Buffer>;

    /// Copies `src`, in CPU memory, into `dst` starting at byte `dst_offset`.
    ///
    /// # Errors
    ///
    /// Range, device and read-only errors as described on the trait.
    fn upload(&self, src: &[u8], dst: &mut Buffer, dst_offset: usize) -> Result<()>;

    /// Copies `dst.len()` bytes from `src`, starting at byte `src_offset`, into `dst` in CPU memory. On a GPU
    /// backend, work queued on the GPU before the call is waited for first.
    ///
    /// # Errors
    ///
    /// Range and device errors as described on the trait.
    fn download(&self, src: &Buffer, src_offset: usize, dst: &mut [u8]) -> Result<()>;

    /// Copies `len` bytes between two buffers on this device.
    ///
    /// # Errors
    ///
    /// Range, device and read-only errors as described on the trait.
    fn copy(&self, src: &Buffer, src_offset: usize, dst: &mut Buffer, dst_offset: usize, len: usize) -> Result<()>;

    /// Sets `len` bytes of `dst`, starting at `offset`, to zero.
    ///
    /// # Errors
    ///
    /// Range, device and read-only errors as described on the trait.
    fn fill_zero(&self, dst: &mut Buffer, offset: usize, len: usize) -> Result<()>;

    /// Waits until all work queued on this backend's device has finished.
    ///
    /// # Errors
    ///
    /// A GPU backend returns an error if the device reported a failure in queued work.
    fn synchronize(&self) -> Result<()>;
}

/// What makes [`MemoryBackend`] a trait only this crate implements.
pub(crate) mod sealed {
    /// Implemented by this crate's backends.
    pub trait Sealed {}
}

/// Returns the backend that manages `device`.
///
/// # Errors
///
/// [`MemError::DeviceUnavailable`] if this build has no backend for the device's kind, or the device
/// does not exist.
pub fn backend_for(device: DeviceId) -> Result<Arc<dyn MemoryBackend>> {
    match device.kind() {
        DeviceKind::Cpu => Ok(Arc::new(cpu::CpuBackend::new())),
        #[cfg(feature = "cuda")]
        DeviceKind::Cuda => Ok(Arc::new(cuda::CudaBackend::open(device.ordinal())?)),
        #[cfg(not(feature = "cuda"))]
        DeviceKind::Cuda => Err(MemError::DeviceUnavailable {
            device,
            reason: "this program was built without NVIDIA GPU support (the `cuda` feature)".to_string(),
        }),
        // An Apple GPU's memory is the Mac's: the libraries that compute on it manage their own buffers.
        DeviceKind::Metal => Err(MemError::DeviceUnavailable {
            device,
            reason: "this library manages no memory of an Apple GPU".to_string(),
        }),
    }
}

/// Returns an error ([`MemError::DeviceMismatch`]) unless `buffer` is on `device`. Backends call this at the start
/// of every method.
pub(crate) fn expect_device(buffer: &Buffer, device: DeviceId) -> Result<()> {
    if buffer.device() == device {
        Ok(())
    } else {
        Err(MemError::DeviceMismatch { expected: device, found: buffer.device() })
    }
}
