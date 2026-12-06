# Changelog

## 0.11.0

The first public release.

- `Buffer`: a block of bytes on one device, with bounds-checked access.
- `MemoryBackend`: allocate, upload, download and copy, for the CPU and (with the `cuda` feature) NVIDIA GPUs.
- `mmap`: a file mapped read-only as a CPU buffer, with hints for the parts read soon or no longer needed.
- `device`: device names, and the list of devices present with their memory.
- `MemError`, the one error type, which names the device where that helps.
