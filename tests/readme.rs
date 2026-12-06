//! The README's example, as written there.

use tensmem::backend::backend_for;
use tensmem::device::DeviceId;

#[test]
fn the_readme_example_runs() -> Result<(), tensmem::MemError> {
    let cpu = backend_for(DeviceId::CPU)?;
    let mut buffer = cpu.allocate_zeroed(1024)?;
    cpu.upload(b"hello", &mut buffer, 0)?;
    assert_eq!(buffer.host_range(0, 5)?, b"hello");
    Ok(())
}
