//! # tensmem: memory for tensors
//!
//! tensmem owns the bytes that a program computes with: a model's weights, its caches and its scratch space. It
//! knows where memory lives (CPU RAM or a GPU's VRAM) and how to allocate it, map files into it, and copy to and
//! from each device.
//!
//! It knows nothing about models, element types, shapes or file formats: those belong to the code that builds tensors
//! on top of its buffers. Keeping tensmem this small means any project can use it on its own.
//!
//! ```text
//!   your code (tensors, models) --> tensmem (bytes on devices) --> tensmath-cuda (the GPU, with `cuda`)
//! ```
//!
//! ## A quick tour
//!
//! | module | what it gives you |
//! |---|---|
//! | [`device`] | names for devices (`cpu`, `cuda:0`) and a list of the devices present |
//! | [`buffer`] | [`Buffer`]: a block of bytes on one device |
//! | [`backend`] | [`MemoryBackend`]: allocate on a device and copy to it, from it and within it |
//! | [`mmap`] | map a file read-only and use it as a CPU buffer; hints for parts of it (read soon, no longer needed) |
//! | [`error`] | [`MemError`], the one error type |
//!
//! ```
//! use tensmem::backend::backend_for;
//! use tensmem::device::DeviceId;
//!
//! let cpu = backend_for(DeviceId::CPU).unwrap();
//! let mut buffer = cpu.allocate_zeroed(1024).unwrap();
//! cpu.upload(b"hello", &mut buffer, 0).unwrap();
//! assert_eq!(buffer.host_range(0, 5).unwrap(), b"hello");
//! ```
//!
//! ## GPUs
//!
//! NVIDIA GPUs are supported with the `cuda` Cargo feature (`backend::cuda`), through tensmath-cuda, which owns
//! the GPU itself: the driver, its memory, copies, queues and kernels. tensmem puts that memory behind
//! [`Buffer`] and [`MemoryBackend`], beside the CPU's. The feature needs no CUDA toolkit to build, and a program
//! built with it still runs on a machine without a GPU: the driver's library is opened at run time, and where it
//! is missing there is simply no `cuda:N` device. Without the feature, none of that code is compiled, and
//! tensmath-cuda is not a dependency.
//!
//! The [`MemoryBackend`] trait and [`device::DeviceKind`] are designed so that other vendors can be
//! added later as further backend modules, without changes elsewhere.
//!
//! ## Unsafe code
//!
//! The crate denies `unsafe` code, except in the modules below, which allow it where they are declared. Each
//! `unsafe` block in them says why it is sound in a `// SAFETY:` comment, and the API they give the rest of the
//! crate, and its users, is safe. A unit test keeps this list and the modules' permissions the same (only module
//! paths are quoted in it).
//!
//! - `backend::cpu`: allocating aligned memory and lending it out as slices
//! - `mmap`: mapping files into memory, and the operating system's hints about them
//!
//! ## Comments
//!
//! The comments in this crate follow `COMMENTING.md` at the repository root.

#![deny(unsafe_code)]

pub mod backend;
pub mod buffer;
pub mod device;
pub mod error;
// May hold `unsafe` code (see the crate docs, "Unsafe code").
#[allow(unsafe_code)]
pub mod mmap;

pub use backend::MemoryBackend;
pub use buffer::Buffer;
pub use device::{DeviceId, DeviceKind, MemoryLimit};
pub use error::{MemError, Result};
/// The GPU library the `cuda` feature is built on, re-exported so that a program names the same version as tensmem
/// does (its `Device`, `GpuBuffer` and kernels appear in [`backend::cuda`]'s API).
#[cfg(feature = "cuda")]
pub use tensmath_cuda;

/// The modules that allow `unsafe` code are exactly those the crate docs list under "Unsafe code": a module given
/// `#[allow(unsafe_code)]` without being listed, or listed without it, fails this test.
#[cfg(test)]
mod unsafe_modules {
    use std::collections::BTreeSet;
    use std::path::Path;

    /// The module path of `file` under `src`: `a/b.rs` and `a/b/mod.rs` are `a::b`, `lib.rs` the crate root.
    fn module_of(src: &Path, file: &Path) -> Vec<String> {
        let mut parts: Vec<String> = file
            .strip_prefix(src)
            .expect("a file under src")
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        let last = parts.pop().expect("a file name");
        if !matches!(last.as_str(), "mod.rs" | "lib.rs" | "main.rs") {
            parts.push(last.trim_end_matches(".rs").to_string());
        }
        parts
    }

    /// The modules declared under `#[allow(unsafe_code)]` in the files of `dir`, as paths from the crate root.
    fn allowed(src: &Path, dir: &Path, found: &mut BTreeSet<String>) {
        for entry in std::fs::read_dir(dir).expect("a source directory") {
            let path = entry.expect("a directory entry").path();
            if path.is_dir() {
                allowed(src, &path, found);
                continue;
            }
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("a source file");
            let lines: Vec<&str> = text.lines().map(str::trim).collect();
            for (i, line) in lines.iter().enumerate() {
                if *line != "#[allow(unsafe_code)]" {
                    continue;
                }
                // The declaration follows, perhaps after other attributes (a `cfg`).
                let declaration = lines[i + 1..].iter().find(|l| !l.starts_with("#[")).expect("a declaration");
                let name = declaration
                    .split_whitespace()
                    .skip_while(|w| *w != "mod")
                    .nth(1)
                    .unwrap_or_else(|| {
                        panic!("{}: #[allow(unsafe_code)] on {declaration:?}, not a module", path.display())
                    })
                    .trim_end_matches(';');
                let mut module = module_of(src, &path);
                module.push(name.to_string());
                found.insert(module.join("::"));
            }
        }
    }

    #[test]
    fn the_modules_allowed_unsafe_code_are_those_the_docs_list() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut found = BTreeSet::new();
        allowed(&src, &src, &mut found);
        let docs = std::fs::read_to_string(src.join("lib.rs")).expect("lib.rs");
        let section = docs.split("//! ## Unsafe code").nth(1).expect("an \"Unsafe code\" section");
        let section = section.split("//! ## ").next().unwrap_or(section);
        let listed: BTreeSet<String> = section
            .lines()
            .filter(|l| l.starts_with("//! - "))
            .flat_map(|l| l.split('`').skip(1).step_by(2).map(str::to_string).collect::<Vec<_>>())
            .collect();
        assert_eq!(
            found, listed,
            "the modules with #[allow(unsafe_code)] (left) and those the crate docs list (right)"
        );
    }
}
