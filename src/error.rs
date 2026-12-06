//! # Errors
//!
//! The one error type every fallible tensmem function returns. Each variant names the device it
//! happened on, where that helps, so that a message such as "out of memory" says *which* memory ran
//! out.
//!
//! tensmem does not log or retry. It reports what went wrong and leaves the decision to the caller.
//! For example, a program that finds a GPU full can place fewer of a model's layers on it.

use std::path::PathBuf;

use crate::device::DeviceId;

/// Everything that can go wrong in tensmem.
///
/// The enum is `#[non_exhaustive]`: new backends (for example a ROCm one) may add variants without
/// breaking callers. Match on the variants you handle and keep a `_` arm.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum MemError {
    /// The device could not provide `requested` bytes.
    #[error("out of memory on {device}: could not allocate {requested} bytes")]
    OutOfMemory {
        /// The device the allocation was made on.
        device: DeviceId,
        /// The size asked for, in bytes.
        requested: usize,
    },

    /// A size or alignment that cannot describe an allocation, for example an alignment that is not
    /// a power of two, or a size so large that rounding it up overflows `usize`.
    #[error("invalid allocation layout: {0}")]
    InvalidLayout(String),

    /// A byte range lies outside the buffer it was asked of.
    #[error("range {offset}..{offset}+{len} is outside a buffer of {size} bytes")]
    OutOfBounds {
        /// Start of the requested range, in bytes from the start of the buffer.
        offset: usize,
        /// Length of the requested range, in bytes.
        len: usize,
        /// Size of the buffer, in bytes.
        size: usize,
    },

    /// Two buffers that must be on the same device, or a buffer and a backend, are on different
    /// devices.
    #[error("device mismatch: expected {expected}, found {found}")]
    DeviceMismatch {
        /// The device the operation runs on.
        expected: DeviceId,
        /// The device the buffer is actually on.
        found: DeviceId,
    },

    /// The buffer cannot be written to: for example, it maps a file read-only.
    #[error("buffer on {0} is read-only")]
    ReadOnly(DeviceId),

    /// The device exists in the [`DeviceKind`](crate::device::DeviceKind) list but this build of
    /// tensmem cannot use it, or the driver could not be opened.
    #[error("device {device} is not available: {reason}")]
    DeviceUnavailable {
        /// The device that was asked for.
        device: DeviceId,
        /// Why it cannot be used, in words a user can act on.
        reason: String,
    },

    /// A GPU driver reported a failure that is none of the above.
    #[error("{device}: {call} failed: {message}")]
    Driver {
        /// The device the driver was working on.
        device: DeviceId,
        /// What was being done, in words: "copying to the GPU".
        call: &'static str,
        /// The driver's own description of the error, with its code.
        message: String,
    },

    /// A memory budget would be exceeded (tensmath-cuda's, for weights on a GPU).
    #[error("memory budget on {device} exceeded: {requested} bytes requested, {available} available")]
    BudgetExceeded {
        /// The device the budget belongs to.
        device: DeviceId,
        /// The size of the reservation asked for, in bytes.
        requested: u64,
        /// What was still unreserved, in bytes.
        available: u64,
    },

    /// An operation a device does not support, in the words of the library that drives it.
    #[error("not supported: {0}")]
    Unsupported(String),

    /// A text such as `"cuda:x"` is not a device name.
    #[error("cannot parse device name {0:?}; expected \"cpu\" or \"<kind>:<ordinal>\" such as \"cuda:0\"")]
    BadDeviceName(String),

    /// Opening or mapping a file failed.
    #[error("I/O error on {path}: {source}")]
    Io {
        /// The file involved.
        path: PathBuf,
        /// The operating-system error.
        #[source]
        source: std::io::Error,
    },
}

/// Shorthand for `Result<T, MemError>`.
pub type Result<T> = std::result::Result<T, MemError>;
