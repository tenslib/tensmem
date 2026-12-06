//! # CPU memory backend
//!
//! Allocates ordinary heap memory for the CPU, aligned for SIMD loads, and copies with `memcpy`.
//!
//! ## Alignment
//!
//! Every CPU allocation starts on a 64-byte boundary ([`CPU_ALIGNMENT`]). Code that computes on a buffer it
//! allocated here may assume this alignment for the buffer's start. It may not
//! assume it for a slice in the middle of a buffer, or for a mapped file (see `mmap.rs`), where the
//! file format decides alignment.
//!
//! ## Contents of new memory
//!
//! [`MemoryBackend::allocate`] promises nothing about the contents. On the CPU, though, handing out
//! uninitialised memory as a `&[u8]` would be undefined behaviour in Rust. So both `allocate` and
//! `allocate_zeroed` return zeroed memory here. For large sizes this is cheap: the allocator asks the
//! operating system for fresh pages, which come already zeroed.
//!
//! ## Not done here
//!
//! Huge pages, NUMA placement, and pinned (page-locked) memory for fast GPU uploads are not done here.
//! Pinned memory belongs to the CUDA backend, because only the CUDA driver can pin pages so that the
//! GPU can read them.

use std::alloc::{self, Layout};
use std::any::Any;
use std::path::Path;
use std::ptr::NonNull;

use crate::backend::{MemoryBackend, expect_device};
use crate::buffer::{Allocation, Buffer};
use crate::device::{DeviceId, DeviceInfo, MemoryLimit};
use crate::error::{MemError, Result};

/// The alignment of every CPU allocation, in bytes: one cache line on x86-64 and on most ARM cores, and enough for
/// AVX-512 loads, the widest SIMD loads there are.
// DECISION: 64 bytes, not page alignment (4096): programs that compute on tensors make many small allocations
// (caches, scratch space), and page alignment would waste memory on each of them.
pub const CPU_ALIGNMENT: usize = 64;

/// The address used as the "pointer" of a zero-length allocation: any non-zero multiple of the
/// alignment would do. Checked at compile time, so it cannot fail at run time.
const DANGLING_ADDRESS: std::num::NonZeroUsize = match std::num::NonZeroUsize::new(CPU_ALIGNMENT) {
    Some(address) => address,
    None => panic!("CPU_ALIGNMENT must not be zero"),
};

/// The backend for CPU memory. It holds no state, so creating one is free.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuBackend;

impl CpuBackend {
    /// Creates the CPU backend.
    pub fn new() -> Self {
        CpuBackend
    }
}

impl crate::backend::sealed::Sealed for CpuBackend {}

impl MemoryBackend for CpuBackend {
    fn device(&self) -> DeviceId {
        DeviceId::CPU
    }

    fn info(&self) -> DeviceInfo {
        let (total_bytes, available) = read_meminfo();
        // A container's limit counts where it is below the machine's memory.
        let limit = container_limit(Path::new("/proc/self/cgroup"), Path::new("/sys/fs/cgroup"))
            .filter(|c| total_bytes.is_none_or(|total| c.limit.bytes < total));
        let free_bytes = match (&limit, available) {
            (Some(c), Some(available)) => Some(available.min(c.available)),
            (Some(c), None) => Some(c.available),
            (None, available) => available,
        };
        DeviceInfo {
            id: DeviceId::CPU,
            name: read_cpu_name().unwrap_or_else(|| "CPU".to_string()),
            total_bytes,
            free_bytes,
            limit: limit.map(|c| c.limit),
            compute_capability: None,
            multiprocessors: None,
            clock_khz: None,
            memory_bandwidth: None,
        }
    }

    fn allocate(&self, len: usize) -> Result<Buffer> {
        // See "Contents of new memory" in the module header for why this is zeroed too.
        self.allocate_zeroed(len)
    }

    fn allocate_zeroed(&self, len: usize) -> Result<Buffer> {
        Ok(Buffer::from_allocation(Box::new(CpuAllocation::new_zeroed(len)?)))
    }

    fn upload(&self, src: &[u8], dst: &mut Buffer, dst_offset: usize) -> Result<()> {
        // "Upload" to the CPU is a plain copy, because the source is already CPU memory.
        expect_device(dst, DeviceId::CPU)?;
        dst.host_range_mut(dst_offset, src.len())?.copy_from_slice(src);
        Ok(())
    }

    fn download(&self, src: &Buffer, src_offset: usize, dst: &mut [u8]) -> Result<()> {
        expect_device(src, DeviceId::CPU)?;
        dst.copy_from_slice(src.host_range(src_offset, dst.len())?);
        Ok(())
    }

    fn copy(&self, src: &Buffer, src_offset: usize, dst: &mut Buffer, dst_offset: usize, len: usize) -> Result<()> {
        expect_device(src, DeviceId::CPU)?;
        expect_device(dst, DeviceId::CPU)?;
        // `src` and `dst` are different `Buffer`s (one is borrowed shared, the other mutably), so the
        // borrow checker has already ruled out overlap, and copy_from_slice is safe to use.
        let from = src.host_range(src_offset, len)?;
        dst.host_range_mut(dst_offset, len)?.copy_from_slice(from);
        Ok(())
    }

    fn fill_zero(&self, dst: &mut Buffer, offset: usize, len: usize) -> Result<()> {
        expect_device(dst, DeviceId::CPU)?;
        dst.host_range_mut(offset, len)?.fill(0);
        Ok(())
    }

    fn synchronize(&self) -> Result<()> {
        // Every CPU copy finished before its method returned, so there is never anything to wait for.
        Ok(())
    }
}

/// Heap memory owned by the CPU backend, aligned to [`CPU_ALIGNMENT`].
#[derive(Debug)]
pub(crate) struct CpuAllocation {
    /// Start of the memory. For a zero-length allocation this is a dangling but aligned pointer
    /// that is never read, written or freed (the global allocator does not accept size 0).
    ptr: NonNull<u8>,
    /// The layout passed to the allocator, which must be passed back unchanged to free the memory.
    layout: Layout,
}

// SAFETY: `CpuAllocation` owns its memory exclusively, as a `Box<[u8]>` would. Moving it to another
// thread moves that ownership, and `&CpuAllocation` only hands out `&[u8]`, which is `Sync`.
unsafe impl Send for CpuAllocation {}
// SAFETY: see the `Send` impl above. Shared references only allow reads.
unsafe impl Sync for CpuAllocation {}

impl CpuAllocation {
    /// Allocates `len` zeroed bytes, aligned to [`CPU_ALIGNMENT`].
    ///
    /// # Errors
    ///
    /// [`MemError::InvalidLayout`] if `len` rounded up to the alignment overflows `isize`, and
    /// [`MemError::OutOfMemory`] if the allocator fails.
    pub(crate) fn new_zeroed(len: usize) -> Result<Self> {
        let layout = Layout::from_size_align(len, CPU_ALIGNMENT)
            .map_err(|e| MemError::InvalidLayout(format!("{len} bytes aligned to {CPU_ALIGNMENT}: {e}")))?;
        if len == 0 {
            // The global allocator must not be called with size 0. A dangling pointer with the right
            // alignment stands in for the memory; since len is 0, no byte behind it is ever touched.
            return Ok(CpuAllocation { ptr: NonNull::without_provenance(DANGLING_ADDRESS), layout });
        }
        // SAFETY: `layout` has a non-zero size (checked just above) and a valid alignment
        // (checked by `Layout::from_size_align`).
        let raw = unsafe { alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(MemError::OutOfMemory { device: DeviceId::CPU, requested: len })?;
        Ok(CpuAllocation { ptr, layout })
    }
}

impl Drop for CpuAllocation {
    fn drop(&mut self) {
        if self.layout.size() != 0 {
            // SAFETY: `ptr` came from `alloc_zeroed` with this same `layout` (see `new_zeroed`), and it
            // is being dropped, so nothing can use the pointer afterwards.
            unsafe { alloc::dealloc(self.ptr.as_ptr(), self.layout) };
        }
    }
}

impl Allocation for CpuAllocation {
    fn device(&self) -> DeviceId {
        DeviceId::CPU
    }

    fn len(&self) -> usize {
        self.layout.size()
    }

    fn host_bytes(&self) -> Option<&[u8]> {
        // SAFETY: `ptr` is valid for `len` bytes, which were initialised (zeroed) at allocation and
        // are only changed through `&mut self`. For len 0 the pointer is dangling but aligned and
        // non-null, which is all `from_raw_parts` requires for an empty slice.
        Some(unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.layout.size()) })
    }

    fn host_bytes_mut(&mut self) -> Option<&mut [u8]> {
        // SAFETY: as for `host_bytes`. `&mut self` guarantees no other reference to the bytes exists.
        Some(unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) })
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

/// Reads total and available memory from `/proc/meminfo`, in bytes. Returns `(None, None)` where
/// that file does not exist (any OS other than Linux).
///
/// "Available" is the kernel's `MemAvailable`: free memory plus page cache it can drop. That is the
/// right figure here, because a mapped model file lives in the page cache too.
fn read_meminfo() -> (Option<u64>, Option<u64>) {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return (None, None);
    };
    // Lines look like "MemTotal:       32768000 kB". The unit is always kB (1024 bytes).
    let field = |name: &str| {
        text.lines()
            .find_map(|line| line.strip_prefix(name))
            .and_then(|rest| rest.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
            .map(|kib| kib * 1024)
    };
    (field("MemTotal:"), field("MemAvailable:"))
}

/// A control group's memory limit, and the memory available within it.
struct Contained {
    limit: MemoryLimit,
    available: u64,
}

/// The tightest memory limit of the control groups this process is in (its own and their parents': a
/// container's limit is often set on a parent), with what is available within it: the limit less what the group
/// uses, plus its page cache, which the kernel drops to stay within it (shared memory excepted). `self_cgroup` is
/// `/proc/self/cgroup` and `root` the control group file system, `/sys/fs/cgroup`, or test copies of them.
///
/// The kernel's documents: Documentation/admin-guide/cgroup-v2.rst (`memory.max`, `memory.current`,
/// `memory.stat` `file` and `shmem`) and cgroup-v1/memory.rst (`memory.limit_in_bytes`, `memory.usage_in_bytes`,
/// `memory.stat` `cache` and `shmem`). Page cache counts against a group's limit in both, so a model file read
/// within a container uses its limit, which `MemAvailable`, the machine's figure, does not show.
fn container_limit(self_cgroup: &Path, root: &Path) -> Option<Contained> {
    let text = std::fs::read_to_string(self_cgroup).ok()?;
    // cgroup v2: "0::/path". v1: "N:memory:/path", the controller perhaps listed with others ("4:cpu,memory:/").
    let (dir, files) = if let Some(path) = text.lines().find_map(|l| l.strip_prefix("0::")) {
        (root.join(path.trim_start_matches('/')), ["memory.max", "memory.current", "file"])
    } else {
        let path = text.lines().find_map(|l| {
            let mut fields = l.splitn(3, ':');
            let (_, controllers, path) = (fields.next()?, fields.next()?, fields.next()?);
            controllers.split(',').any(|c| c == "memory").then_some(path)
        })?;
        (
            root.join("memory").join(path.trim_start_matches('/')),
            ["memory.limit_in_bytes", "memory.usage_in_bytes", "cache"],
        )
    };
    let [max_file, current_file, cache_key] = files;
    let number = |path: &Path| std::fs::read_to_string(path).ok()?.trim().parse::<u64>().ok();
    let stat = |dir: &Path, key: &str| {
        let text = std::fs::read_to_string(dir.join("memory.stat")).ok()?;
        text.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix(' ')?.trim().parse::<u64>().ok())
    };
    let mut tightest: Option<Contained> = None;
    // The group and its parents, up to the file system's root.
    for level in dir.ancestors().take_while(|d| d.starts_with(root)) {
        let max = level.join(max_file);
        // "max" (v2), or a figure near 2^63 (v1), means no limit at this level.
        let Some(bytes) = number(&max).filter(|&b| b < 1 << 62) else { continue };
        let used = number(&level.join(current_file)).unwrap_or(0);
        let cache = stat(level, cache_key).unwrap_or(0).saturating_sub(stat(level, "shmem").unwrap_or(0));
        let available = bytes.saturating_sub(used) + cache.min(used);
        if tightest.as_ref().is_none_or(|t| available < t.available) {
            let what = format!("the container's memory limit ({})", max.display());
            tightest = Some(Contained { limit: MemoryLimit { bytes, what }, available });
        }
    }
    tightest
}

/// Reads the CPU model name from `/proc/cpuinfo`, where it exists.
fn read_cpu_name() -> Option<String> {
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let line = text.lines().find(|line| line.starts_with("model name"))?;
    Some(line.split_once(':')?.1.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A copy of `/proc/self/cgroup` and a control group tree, in a new temporary folder.
    fn cgroups(self_cgroup: &str, files: &[(&str, &str)]) -> std::path::PathBuf {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("tensmem-cgroup-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("fs")).unwrap();
        std::fs::write(dir.join("self"), self_cgroup).unwrap();
        for (path, text) in files {
            let path = dir.join("fs").join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        dir
    }

    /// cgroup v2: the tightest of the group's and its parents' limits, with its page cache (less shared memory)
    /// counted as available; "max" is no limit; no limit anywhere is none.
    #[test]
    fn a_containers_memory_limit_is_read_from_its_control_groups() {
        const GIB: u64 = 1 << 30;
        let dir = cgroups(
            "0::/box/app\n",
            &[
                ("box/memory.max", "34359738368\n"),
                ("box/memory.current", "22548578304\n"),
                ("box/memory.stat", "anon 1073741824\nfile 20401094656\nshmem 4096\n"),
                ("box/app/memory.max", "max\n"),
                ("box/app/memory.current", "100\n"),
            ],
        );
        let c = container_limit(&dir.join("self"), &dir.join("fs")).expect("a limit");
        assert_eq!(c.limit.bytes, 32 * GIB);
        assert!(c.limit.what.replace('\\', "/").contains("box/memory.max"), "{}", c.limit.what);
        // 32 GiB less 21 GiB used, plus the 19 GiB of page cache in it.
        assert_eq!(c.available, 32 * GIB - 22548578304 + 20401094656 - 4096);

        // A parent's looser limit does not hide the group's own tighter one.
        let dir = cgroups(
            "0::/box/app\n",
            &[
                ("box/memory.max", "68719476736\n"),
                ("box/app/memory.max", "8589934592\n"),
                ("box/app/memory.current", "1073741824\n"),
            ],
        );
        assert_eq!(container_limit(&dir.join("self"), &dir.join("fs")).unwrap().limit.bytes, 8 * GIB);

        let dir = cgroups("0::/\n", &[("memory.max", "max\n")]);
        assert!(container_limit(&dir.join("self"), &dir.join("fs")).is_none());
    }

    /// cgroup v1: the memory controller's line, its limit and cache; its "no limit" figure is none.
    #[test]
    fn a_cgroup_v1_memory_limit_is_read_too() {
        let dir = cgroups(
            "5:cpu,cpuacct:/\n4:memory:/docker/abc\n",
            &[
                ("memory/docker/abc/memory.limit_in_bytes", "4294967296\n"),
                ("memory/docker/abc/memory.usage_in_bytes", "3221225472\n"),
                ("memory/docker/abc/memory.stat", "cache 2147483648\nshmem 0\n"),
                ("memory/docker/memory.limit_in_bytes", "9223372036854771712\n"),
            ],
        );
        let c = container_limit(&dir.join("self"), &dir.join("fs")).expect("a limit");
        assert_eq!((c.limit.bytes, c.available), (4 << 30, (1 << 30) + (2 << 30)));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn allocations_are_aligned_and_zeroed() {
        let backend = CpuBackend::new();
        for len in [0, 1, 63, 64, 65, 4096, 1 << 20] {
            let buffer = backend.allocate_zeroed(len).unwrap();
            let bytes = buffer.as_host_slice().unwrap();
            assert_eq!(bytes.len(), len);
            assert_eq!(bytes.as_ptr() as usize % CPU_ALIGNMENT, 0, "len {len}");
            assert!(bytes.iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn upload_download_and_copy_round_trip() {
        let backend = CpuBackend::new();
        let mut a = backend.allocate(8).unwrap();
        let mut b = backend.allocate(8).unwrap();
        backend.upload(&[1, 2, 3, 4], &mut a, 2).unwrap();
        backend.copy(&a, 2, &mut b, 0, 4).unwrap();
        backend.fill_zero(&mut b, 1, 2).unwrap();
        let mut out = [0u8; 4];
        backend.download(&b, 0, &mut out).unwrap();
        assert_eq!(out, [1, 0, 0, 4]);
        assert!(backend.upload(&[0; 9], &mut a, 0).is_err());
    }

    #[test]
    fn huge_requests_fail_cleanly() {
        assert!(CpuAllocation::new_zeroed(usize::MAX).is_err());
    }
}
