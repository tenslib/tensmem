# Changelog

## 0.11.3

- `DeviceKind::Metal` (`metal`, `metal:<n>`): an Apple GPU named as a device, for the errors and placements of the
  libraries that compute on it. tensmem has no backend for it: on Apple silicon its memory is the Mac's, which those
  libraries manage.
- Built on tensmath-cuda 0.2.9 (was 0.2.8), which builds with tensmath 0.1.4.

## 0.11.2

- Built on tensmath-cuda 0.2.8 (was 0.2.7), which can say whether the driver is compiling kernels, for a program
  to explain a slow first run on a new GPU or driver. No change to this crate's API.

## 0.11.1

- Built on tensmath-cuda 0.2.7 (was 0.2.1), for the libraries that use the two together: its kernels for 4-bit
  NVFP4 and MXFP4 weights, faster prompts and long replies. No change to this crate's API.

## 0.11.0

The first public release.

- `Buffer`: a block of bytes on one device, with bounds-checked access.
- `MemoryBackend`: allocate, upload, download and copy, for the CPU and (with the `cuda` feature) NVIDIA GPUs.
- `mmap`: a file mapped read-only as a CPU buffer, with hints for the parts read soon or no longer needed.
- `device`: device names, and the list of devices present with their memory.
- `MemError`, the one error type, which names the device where that helps.
