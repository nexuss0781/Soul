//! Durable persistence in the `.smem` binary format.
//!
//! * [`crc32c`] — integrity checksums.
//! * [`format`](mod@format) — byte-level layout (superblock, region descriptors, slots).
//! * [`file`](mod@file) — atomic creation, locking, positional slot I/O, durability.
//!
//! Recovery (rebuilding rings from slots) lives in the modality store, which
//! owns the ring state.

pub mod crc32c;
pub mod file;
pub mod format;

pub use file::{Durability, FileStats, OpenReport, StoreFile};
pub use format::{Superblock, FILE_EXTENSION};
