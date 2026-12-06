//! A file mapped read-only (tensmem's `mmap`), page-locked for the GPU (tensmath-cuda's driver), copied to the GPU on
//! a second stream. An integration test, because page-locking is `unsafe` and the library allows `unsafe` code only
//! in the modules its docs list.
#![cfg(feature = "cuda")]

use tensmem::backend::cuda::CudaBackend;

/// The first GPU's backend, or `None` (with a note) on a machine without one.
fn gpu() -> Option<CudaBackend> {
    CudaBackend::open(0).inspect_err(|error| eprintln!("skipped, no GPU: {error}")).ok()
}

/// A file mapped read-only, registered with the GPU, can be copied from on a second stream (where the GPU and
/// driver allow it: some virtual machines' GPUs do not).
#[test]
fn a_mapped_file_is_copied_to_the_gpu_while_kernels_run() {
    let Some(gpu) = gpu() else { return };
    let device = gpu.gpu();
    if !device.supports_read_only_registration() {
        eprintln!("skipped: this GPU and driver cannot register read-only memory");
        return;
    }
    let host: Vec<u8> = (0..1 << 20).map(|i: u32| (i % 251) as u8).collect();
    let dir = std::env::temp_dir().join(format!("tensmem-register-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("weights.bin");
    std::fs::write(&path, &host).unwrap();
    let mapped = tensmem::mmap::map_file(&path).unwrap();
    let mapped_bytes = mapped.as_host_slice().unwrap();
    let copies = device.new_stream().unwrap();
    let mut x_gpu = device.allocate(host.len()).unwrap();
    // SAFETY: `mapped` outlives the registration, dropped before it below.
    let registration = unsafe { device.register_host(mapped_bytes, true) }.unwrap();
    // SAFETY: the mapping stays unchanged until `copies` is synchronised.
    unsafe { device.upload_async(&mapped_bytes[4096..], &mut x_gpu, 0, &copies) }.unwrap();
    copies.synchronize().unwrap();
    let mut back = vec![0u8; host.len() - 4096];
    device.download(&x_gpu, 0, &mut back).unwrap();
    assert_eq!(back, host[4096..]);
    drop(registration);
    drop(mapped);
    std::fs::remove_dir_all(&dir).unwrap();
}
