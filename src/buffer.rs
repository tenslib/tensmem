//! # Buffers
//!
//! A [`Buffer`] is one contiguous block of bytes on one device. It is the one memory type a program needs to pass
//! around, whatever is in it: a model's weights, a cache, scratch space. Code that receives a `Buffer` does not
//! need to know how the memory was obtained.
//!
//! ```text
//!   Buffer --owns--> Box<dyn Allocation>
//!                      +-- CpuAllocation   (backend/cpu.rs: aligned heap memory)
//!                      +-- MappedFile      (mmap.rs: a file mapped read-only)
//!                      +-- GpuBuffer       (backend/cuda.rs: a GPU's memory, with the `cuda` feature)
//! ```
//!
//! `Allocation` is the small private interface every kind of memory implements. A `Buffer` adds bounds-checked
//! access on top of it.
//!
//! A buffer has no element type or shape: giving bytes a meaning is its user's job. Copying between devices
//! goes through a [`MemoryBackend`](crate::backend::MemoryBackend), because only the backend knows how
//! to move bytes to and from its device.

use std::any::Any;
use std::fmt;

use crate::device::DeviceId;
use crate::error::{MemError, Result};

/// One block of memory owned by a backend.
///
/// Private to the crate: a new kind of memory (a new GPU backend, pinned host memory) is added here, as a module
/// that implements this. The memory is freed when the value is dropped.
///
/// The `host_bytes` methods return `Some` only for memory the CPU can read directly. GPU memory
/// returns `None`, and its backend reaches its own allocation type through `as_any` and
/// `downcast_ref`.
pub(crate) trait Allocation: Send + Sync + fmt::Debug {
    /// The device this memory is on.
    fn device(&self) -> DeviceId;

    /// The size of the memory, in bytes.
    fn len(&self) -> usize;

    /// True if `len()` is 0.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The memory as a byte slice, if the CPU can read it directly.
    fn host_bytes(&self) -> Option<&[u8]>;

    /// The memory as a mutable byte slice, if the CPU can write it directly. Read-only memory, such as
    /// a mapped file, returns `None` even though `host_bytes` returns `Some`.
    fn host_bytes_mut(&mut self) -> Option<&mut [u8]>;

    /// True if the memory can be written. Read-only mappings return false.
    fn is_writable(&self) -> bool;

    /// For backends: lets a backend recover its own concrete allocation type.
    fn as_any(&self) -> &dyn Any;

    /// For backends: the mutable form of [`as_any`](Allocation::as_any).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// A contiguous block of bytes on one device.
///
/// Create one with a [`MemoryBackend`](crate::backend::MemoryBackend) (`allocate`,
/// `allocate_zeroed`) or by mapping a file ([`map_file`](crate::mmap::map_file)). To share one buffer
/// between many readers, for example a weights file used by every layer, wrap it in
/// `std::sync::Arc`.
pub struct Buffer {
    allocation: Box<dyn Allocation>,
}

impl Buffer {
    /// Wraps an allocation.
    pub(crate) fn from_allocation(allocation: Box<dyn Allocation>) -> Self {
        Buffer { allocation }
    }

    /// The device the bytes are on.
    pub fn device(&self) -> DeviceId {
        self.allocation.device()
    }

    /// The size, in bytes.
    pub fn len(&self) -> usize {
        self.allocation.len()
    }

    /// True if the buffer holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.allocation.is_empty()
    }

    /// True if the buffer can be written.
    pub fn is_writable(&self) -> bool {
        self.allocation.is_writable()
    }

    /// The whole buffer as bytes, if it is in CPU memory.
    pub fn as_host_slice(&self) -> Option<&[u8]> {
        self.allocation.host_bytes()
    }

    /// The whole buffer as mutable bytes, if it is in writable CPU memory.
    pub fn as_host_slice_mut(&mut self) -> Option<&mut [u8]> {
        self.allocation.host_bytes_mut()
    }

    /// The bytes `offset .. offset + len`, which must be in CPU memory.
    ///
    /// # Errors
    ///
    /// - [`MemError::OutOfBounds`] if the range does not lie inside the buffer.
    /// - [`MemError::DeviceMismatch`] if the buffer is not in CPU memory.
    pub fn host_range(&self, offset: usize, len: usize) -> Result<&[u8]> {
        self.check_range(offset, len)?;
        let bytes =
            self.as_host_slice().ok_or(MemError::DeviceMismatch { expected: DeviceId::CPU, found: self.device() })?;
        Ok(&bytes[offset..offset + len])
    }

    /// The bytes `offset .. offset + len` for writing. The buffer must be in writable CPU memory.
    ///
    /// # Errors
    ///
    /// - [`MemError::OutOfBounds`] if the range does not lie inside the buffer.
    /// - [`MemError::DeviceMismatch`] if the buffer is not in CPU memory.
    /// - [`MemError::ReadOnly`] if the buffer cannot be written.
    pub fn host_range_mut(&mut self, offset: usize, len: usize) -> Result<&mut [u8]> {
        self.check_range(offset, len)?;
        let device = self.device();
        if !device.is_host() {
            return Err(MemError::DeviceMismatch { expected: DeviceId::CPU, found: device });
        }
        let bytes = self.as_host_slice_mut().ok_or(MemError::ReadOnly(device))?;
        Ok(&mut bytes[offset..offset + len])
    }

    /// Checks that `offset .. offset + len` lies inside the buffer, without overflowing.
    ///
    /// # Errors
    ///
    /// [`MemError::OutOfBounds`] if it does not.
    pub fn check_range(&self, offset: usize, len: usize) -> Result<()> {
        let size = self.len();
        match offset.checked_add(len) {
            Some(end) if end <= size => Ok(()),
            _ => Err(MemError::OutOfBounds { offset, len, size }),
        }
    }

    /// Tells the operating system how bytes `offset .. offset + len` will be read, when this buffer is a
    /// mapped file ([`crate::mmap`]); for any other buffer it does nothing. Only speed and memory use
    /// change, never the contents. See [`AccessHint`](crate::mmap::AccessHint).
    pub fn advise(&self, offset: usize, len: usize, hint: crate::mmap::AccessHint) {
        if let Some(map) = self.allocation.as_any().downcast_ref::<crate::mmap::MappedFile>() {
            map.advise_range(offset, len, hint);
        }
    }

    /// The underlying allocation, for backends.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn allocation(&self) -> &dyn Allocation {
        self.allocation.as_ref()
    }

    /// The underlying allocation, mutably, for backends.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn allocation_mut(&mut self) -> &mut dyn Allocation {
        self.allocation.as_mut()
    }
}

impl fmt::Debug for Buffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Print where the buffer is and how big it is, never its contents: buffers are often gigabytes.
        f.debug_struct("Buffer")
            .field("device", &self.device())
            .field("len", &self.len())
            .field("writable", &self.is_writable())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use crate::backend::MemoryBackend;
    use crate::backend::cpu::CpuBackend;
    use crate::error::MemError;

    #[test]
    fn ranges_are_bounds_checked() {
        let mut buffer = CpuBackend::new().allocate_zeroed(16).unwrap();
        assert!(buffer.host_range(0, 16).is_ok());
        assert!(buffer.host_range(16, 0).is_ok());
        assert!(matches!(buffer.host_range(8, 9), Err(MemError::OutOfBounds { .. })));
        assert!(matches!(buffer.host_range(usize::MAX, 2), Err(MemError::OutOfBounds { .. })));
        buffer.host_range_mut(4, 4).unwrap().copy_from_slice(&[1, 2, 3, 4]);
        assert_eq!(buffer.host_range(3, 6).unwrap(), &[0, 1, 2, 3, 4, 0]);
    }
}
