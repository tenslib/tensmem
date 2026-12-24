# tensmem

Memory for programs that work with big blocks of numbers, on the processor or an NVIDIA graphics card.

It's one of the [tenslib](https://github.com/tenslib) libraries, a spare time project I started to learn how language models work.
It works on its own too. It knows nothing about models, so you can use it for anything.

- **One type for all of it:** a `Buffer` is a block of bytes. It can be ordinary memory, a file, or memory on a graphics card, and
  the code using it doesn't need to know which.
- **Files as memory:** a file of any size can be used as a read-only buffer. The system loads the parts you touch, and you can tell
  it which parts you'll want soon or have finished with.
- **A list of devices,** with how much memory each has. On Linux that includes any limit your container has.
- **Graphics cards are optional:** turn on the `cuda` feature if you want them. You don't need the CUDA toolkit, and the program
  still runs on a computer without a card.

```toml
[dependencies]
tensmem = "0.12"                                      # CPU memory and mapped files
# tensmem = { version = "0.12", features = ["cuda"] } # with NVIDIA GPUs
```

```rust
use tensmem::backend::backend_for;
use tensmem::device::DeviceId;

let cpu = backend_for(DeviceId::CPU)?;
let mut buffer = cpu.allocate_zeroed(1024)?;
cpu.upload(b"hello", &mut buffer, 0)?;
assert_eq!(buffer.host_range(0, 5)?, b"hello");
```

| Module | What's in it |
|---|---|
| `device` | device names (`cpu`, `cuda:0`) and the list of what you have |
| `buffer` | `Buffer`, a block of bytes on one device |
| `backend` | `MemoryBackend`: allocate, upload, download and copy |
| `mmap` | files as buffers |

## NVIDIA cards

With the `cuda` feature, a card's memory is just another kind of `Buffer`:

- `backend_for(cuda:0)` gives you the card's `MemoryBackend`. `CudaBackend::open(0)` is the same thing as its own type.
- `list_devices` includes the cards, with their free memory, compute capability, multiprocessor count, clock and memory bandwidth.
- `Buffer::gpu` and `CudaBackend::gpu` give you what's underneath, if you want to run kernels on it. That part is
  [tensmath-cuda](https://github.com/tensmath/tensmath-cuda), which you can also reach as `tensmem::tensmath_cuda`, so the versions
  always match.
- Its errors turn into `MemError`, which names the card (`cuda:0`).

If there's no NVIDIA driver, there's simply no `cuda` device in the list. Other makes of card could be added as more backends.

## One thing to watch out for

Don't let another program change a file while you have it mapped. No library can protect you from that one: `mmap` explains why.

Apart from two modules, there's no `unsafe` code, and each `unsafe` block says why it's all right.

## Working on it

`make check` runs everything: formatting, clippy, docs and tests. You need Rust 1.99 or later. How comments are written is in
[COMMENTING.md](COMMENTING.md). The graphics card tests skip themselves if you don't have one.

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
