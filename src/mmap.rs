//! # Memory-mapped files
//!
//! Maps a whole file into the address space, read-only, and presents it as a CPU [`Buffer`].
//!
//! Model files are large: several gigabytes is normal. Reading one into heap memory would need that
//! much free RAM, and the copy takes time. Mapping it instead lets the operating system load pages on
//! demand from its page cache. Several processes running the same model then share one copy, and on
//! the CPU, tensors can be used where they lie in the file ("zero-copy"). For a GPU, the mapped bytes
//! are the source of the upload.
//!
//! ```text
//!   model.gguf on disk --mmap--> MappedFile (read-only CPU Buffer)
//!                                   +-- CPU kernels read tensors in place
//!                                   +-- GPU backend uploads slices to VRAM
//! ```
//!
//! ## Alignment
//!
//! The start of the mapping is page-aligned (at least 4096 bytes). Where a tensor sits inside the file
//! is up to the file format, so a tensor slice may be less aligned than its element type needs. For
//! example, safetensors does not pad its tensor offsets. Whoever reads tensors out of a mapped file must check
//! this, and copy a tensor that is not aligned for its type.
//!
//! ## The one real hazard
//!
//! If another program truncates or rewrites the file while it is mapped, reads of the changed part can
//! return different bytes. Reads past a truncated end crash the process with SIGBUS. This cannot be
//! prevented from inside the process. It is the reason memmap2's `Mmap::map` is `unsafe`. [`map_file`] and
//! [`MappedFile::open`] are safe functions all the same, as a program cannot check what other programs do: a
//! program that maps files must tell its users not to change a file while the program is using it, and must not
//! map a file it cannot trust to stay as it is.

use std::any::Any;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::buffer::{Allocation, Buffer};
use crate::device::DeviceId;
use crate::error::{MemError, Result};

/// A file mapped read-only into memory.
///
/// Most code uses [`map_file`] and treats the result as an ordinary [`Buffer`]. Use `MappedFile`
/// directly to give the operating system access-pattern hints with [`advise`](MappedFile::advise).
#[derive(Debug)]
pub struct MappedFile {
    path: PathBuf,
    map: Mmap,
    /// Kept open for `posix_fadvise` ([`AccessHint::NotNeeded`]), which Linux has and macOS and Windows do not.
    #[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
    file: File,
}

/// How a mapping is about to be read, so the operating system can read ahead or not.
///
/// These are hints. On systems without `madvise` they do nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessHint {
    /// The bytes will be read from start to end once, as when uploading weights to a GPU. The kernel
    /// reads further ahead.
    Sequential,
    /// The bytes will be read in no particular order, as when the CPU runs layers from the mapping.
    /// The kernel reads less ahead.
    Random,
    /// The bytes are needed soon. The kernel starts reading them in the background now.
    WillNeed,
    /// The bytes will not be read again soon, as after uploading weights to a GPU. The pages are
    /// unmapped from this process and dropped from the page cache, which leaves the memory to the parts
    /// of the file that are still read; a later read loads them from the file again. On Linux and Android the
    /// pages are also dropped from the page cache; on other Unix systems they are only unmapped, and the system
    /// drops them when it needs the memory; on Windows nothing happens.
    NotNeeded,
}

impl MappedFile {
    /// Maps the whole of `path`, read-only. The file must not be changed or cut short by anything while it is
    /// mapped (the module's "The one real hazard").
    ///
    /// # Errors
    ///
    /// [`MemError::Io`] if the file cannot be opened or mapped.
    pub fn open(path: &Path) -> Result<Self> {
        let io_error = |source| MemError::Io { path: path.to_path_buf(), source };
        let file = File::open(path).map_err(io_error)?;
        // SAFETY: mapping a file is only unsound if the file is changed while mapped (see "The one
        // real hazard" in the module header). We map read-only, so this process never changes it;
        // other processes changing it is a documented usage error.
        let map = unsafe { Mmap::map(&file) }.map_err(io_error)?;
        Ok(MappedFile { path: path.to_path_buf(), map, file })
    }

    /// The path the file was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Tells the operating system how the mapping will be read. Failures are ignored, because a hint
    /// that is not taken only affects speed.
    pub fn advise(&self, hint: AccessHint) {
        self.advise_range(0, self.map.len(), hint);
    }

    /// [`advise`](MappedFile::advise) for `len` bytes from `offset` only. The hints work on whole
    /// pages: `NotNeeded` covers only the pages that lie wholly inside the range, so bytes beside it
    /// stay where they are, and the others cover every page the range touches. A range outside the
    /// mapping is cut to it.
    pub fn advise_range(&self, offset: usize, len: usize, hint: AccessHint) {
        #[cfg(unix)]
        {
            let offset = offset.min(self.map.len());
            let end = offset.saturating_add(len).min(self.map.len());
            let page = page_size();
            let (start, end) = if hint == AccessHint::NotNeeded {
                (offset.div_ceil(page) * page, end / page * page)
            } else {
                (offset / page * page, end)
            };
            if start >= end {
                return;
            }
            let advice = match hint {
                AccessHint::Sequential => memmap2::Advice::Sequential,
                AccessHint::Random => memmap2::Advice::Random,
                AccessHint::WillNeed => memmap2::Advice::WillNeed,
                AccessHint::NotNeeded => {
                    // SAFETY: MADV_DONTNEED on a read-only mapping of a file takes its pages out of this
                    // process; a later read brings them back from the file. The mapping is never written,
                    // so its pages equal the file's: no contents change.
                    let _ = unsafe {
                        self.map.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, start, end - start)
                    };
                    // With the pages unmapped, the page cache may drop them. The mapping starts at
                    // offset 0 of the file, so the range is the same in both. macOS has no
                    // posix_fadvise; there the pages are only unmapped, and the system drops them from
                    // its cache when it needs the memory.
                    #[cfg(any(target_os = "linux", target_os = "android"))]
                    {
                        use std::os::fd::AsRawFd;
                        // SAFETY: an advisory call on an open descriptor; it changes no memory of ours.
                        let _ = unsafe {
                            libc::posix_fadvise(
                                self.file.as_raw_fd(),
                                start as libc::off_t,
                                (end - start) as libc::off_t,
                                libc::POSIX_FADV_DONTNEED,
                            )
                        };
                    }
                    return;
                }
            };
            let _ = self.map.advise_range(advice, start, end - start);
        }
        #[cfg(not(unix))]
        let _ = (offset, len, hint);
    }

    /// Wraps this mapping in a [`Buffer`].
    pub fn into_buffer(self) -> Buffer {
        Buffer::from_allocation(Box::new(self))
    }
}

/// The system's page size, for aligning [`MappedFile::advise_range`].
#[cfg(unix)]
fn page_size() -> usize {
    // SAFETY: sysconf only reads a system value.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(size).ok().filter(|&s| s > 0).unwrap_or(4096)
}

/// Maps the whole of `path` read-only and returns it as a CPU [`Buffer`]. The file must not be changed or cut
/// short by anything while it is mapped (the module's "The one real hazard").
///
/// # Errors
///
/// [`MemError::Io`] if the file cannot be opened or mapped.
///
/// # Examples
///
/// ```no_run
/// let weights = tensmem::mmap::map_file("model.gguf".as_ref()).unwrap();
/// let magic = weights.host_range(0, 4).unwrap();
/// assert_eq!(magic, b"GGUF");
/// ```
pub fn map_file(path: &Path) -> Result<Buffer> {
    Ok(MappedFile::open(path)?.into_buffer())
}

impl Allocation for MappedFile {
    fn device(&self) -> DeviceId {
        DeviceId::CPU
    }

    fn len(&self) -> usize {
        self.map.len()
    }

    fn host_bytes(&self) -> Option<&[u8]> {
        Some(&self.map)
    }

    fn host_bytes_mut(&mut self) -> Option<&mut [u8]> {
        // The mapping is read-only; writing to it would fault.
        None
    }

    fn is_writable(&self) -> bool {
        false
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn maps_a_file_read_only() {
        let dir = std::env::temp_dir().join(format!("tensmem-mmap-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bytes.bin");
        File::create(&path).unwrap().write_all(b"GGUF\x03\x00\x00\x00").unwrap();

        let mut buffer = map_file(&path).unwrap();
        assert_eq!(buffer.len(), 8);
        assert_eq!(buffer.host_range(0, 4).unwrap(), b"GGUF");
        assert!(!buffer.is_writable());
        assert!(matches!(buffer.host_range_mut(0, 1), Err(MemError::ReadOnly(_))));

        drop(buffer);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn hints_leave_the_contents_alone() {
        let dir = std::env::temp_dir().join(format!("tensmem-mmap-hint-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bytes.bin");
        let bytes: Vec<u8> = (0..3 * 4096 + 100).map(|i| (i % 251) as u8).collect();
        File::create(&path).unwrap().write_all(&bytes).unwrap();

        let buffer = map_file(&path).unwrap();
        for hint in [AccessHint::NotNeeded, AccessHint::WillNeed, AccessHint::Sequential, AccessHint::Random] {
            buffer.advise(0, buffer.len(), hint);
            buffer.advise(10, 5000, hint);
            buffer.advise(bytes.len() - 1, 1000, hint);
            // A range that starts past the end, or whose end overflows, is cut to nothing.
            buffer.advise(usize::MAX, 0, hint);
            buffer.advise(usize::MAX - 5, 100, hint);
            buffer.advise(bytes.len() + 4096, 10, hint);
            assert_eq!(buffer.as_host_slice().unwrap(), bytes.as_slice());
        }
        // A buffer that is not a mapping takes the hint and ignores it.
        let owned = crate::backend::MemoryBackend::allocate(&crate::backend::cpu::CpuBackend::new(), 16).unwrap();
        owned.advise(0, 16, AccessHint::NotNeeded);

        drop(buffer);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn missing_file_is_an_io_error() {
        let err = map_file(Path::new("/nonexistent/tensmem/file")).unwrap_err();
        assert!(matches!(err, MemError::Io { .. }));
    }
}
