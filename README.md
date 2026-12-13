# tensmem

Memory for tensors: the bytes a program computes with, on the CPU or on a GPU, behind one buffer type. tensmem
allocates memory, maps files read-only, and copies to and from each device. It knows nothing about models,
element types or file formats, so any project can use it on its own.

One of the [tenslib](https://github.com/tenslib) libraries for running language models in Rust.

- **One buffer type:** a `Buffer` is a block of bytes on one device (CPU RAM, a mapped file, a GPU's memory), with
  bounds-checked access. Code that receives one does not need to know how the memory was obtained.
- **Mapped files:** a file of any size as a read-only CPU buffer, loaded by the operating system page by page, with
  hints for the parts that will be read soon or are no longer needed.
- **Devices:** names (`cpu`, `cuda:0`), the list of devices present (with each GPU's memory, and the CPU's memory
  and any container limit on Linux), and a `MemoryBackend` for each: allocate, upload, download, copy.
- **GPUs are optional:** without features there is no GPU code and no GPU dependency. The `cuda` feature adds NVIDIA
  GPUs; it needs no CUDA toolkit to build, and a program built with it still runs on a machine without a GPU.
- **A safe API:** `unsafe` code is confined to two modules, each block with its reason. One hazard no library can
  remove: a file must not be changed by another program while it is mapped (see `mmap`).

```toml
[dependencies]
tensmem = "0.11"                                      # CPU memory and mapped files
# tensmem = { version = "0.11", features = ["cuda"] } # with NVIDIA GPUs
```

```rust
use tensmem::backend::backend_for;
use tensmem::device::DeviceId;

let cpu = backend_for(DeviceId::CPU)?;
let mut buffer = cpu.allocate_zeroed(1024)?;
cpu.upload(b"hello", &mut buffer, 0)?;
assert_eq!(buffer.host_range(0, 5)?, b"hello");
```

| module | what it gives you |
|---|---|
| `device` | device names (`cpu`, `cuda:0`) and the list of devices present |
| `buffer` | `Buffer`: a block of bytes on one device |
| `backend` | `MemoryBackend`: allocate, upload, download and copy on a device |
| `mmap` | map a file read-only and use it as a CPU buffer; hints for parts of it (read soon, no longer needed) |

## NVIDIA GPUs

With the `cuda` feature (`backend::cuda`), GPU memory is one more kind of `Buffer`, and `cuda:N` devices are
listed and have a `MemoryBackend`. The GPU itself (the driver, its memory, copies, queues and kernels) is
[tensmath-cuda](https://github.com/tensmath/tensmath-cuda)'s `driver`, which the feature brings in:

- `backend_for(cuda:0)` gives the GPU's `MemoryBackend`: allocate, upload, download, copy and clear GPU memory as
  `Buffer`s. `CudaBackend::open(0)` gives the same as its own type.
- `Buffer::gpu` gives the tensmath-cuda `GpuBuffer` inside a GPU buffer, to hand to its kernels; `CudaBackend::gpu`
  gives the GPU itself, for streams, events and page-locking host memory (a mapped file too). tensmath-cuda is
  re-exported as `tensmem::tensmath_cuda`, so the two always match.
- `list_devices` lists the GPUs after the CPU, with free memory, compute capability, multiprocessor count, clock
  and theoretical memory bandwidth.
- tensmath-cuda's errors convert into `MemError`, the GPU named as a device (`cuda:0`).

The NVIDIA driver's own library (`libcuda`) is opened at run time; on a machine without it there is simply no
`cuda:N` device.

The `MemoryBackend` trait and `DeviceKind` are designed so that more GPU vendors can be added to the crate as
further backend modules.

## Checks

```bash
make check      # fmt, clippy, docs and tests, without and with the `cuda` feature
```

CI runs the same for each push and pull request, on Linux and macOS. The GPU tests skip themselves, with a note, on
a machine that has no NVIDIA GPU. It needs Rust 1.99 or later.

The comment standard is in [COMMENTING.md](COMMENTING.md). Every public item is documented, and every
`unsafe` block explains why it is sound.

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
