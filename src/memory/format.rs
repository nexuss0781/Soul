//! Shared file-format primitives: FNV-1a 64, atomic replacement, directory sync.
//!
//! Every persistent store in the lesson obeys the same rules (memory spec §9.3):
//! a unique magic and version, a self-describing header, length-prefixed
//! records, one checksum algorithm, one writer, and atomic replacement where
//! the store can be replaced wholesale.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};

use std::path::{Path, PathBuf};

use super::error::{MemoryError, MemoryResult};

/// FNV-1a 64 offset basis.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64 prime.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// FNV-1a 64 over `bytes`; the one checksum used by every store.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Lowercase hexadecimal of a checksum, `0000000000000000` padded to 16 digits.
pub fn checksum_hex(checksum: u64) -> String {
    format!("{checksum:016x}")
}

/// Encodes `text` as a JSON string literal.
pub fn json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Writes `bytes` to `path` atomically: temp file, fsync, rename, directory sync.
///
/// The temporary file lives beside the destination so the rename stays inside
/// one filesystem. A crash either leaves the previous file or the new one; it
/// can never leave a torn file at `path`.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> MemoryResult<()> {
    let parent = path.parent().ok_or(MemoryError::Invalid(
        "atomic write target has no parent directory",
    ))?;
    fs::create_dir_all(parent).map_err(|source| MemoryError::io("creating directory", source))?;
    let temp = temp_beside(path);
    let write = (|| -> io::Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;
        file.write_all(bytes)?;
        file.flush()?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temp, path)?;
        sync_directory(parent)?;
        Ok(())
    })();
    match write {
        Ok(()) => Ok(()),
        Err(source) => {
            let _ = fs::remove_file(&temp);
            Err(MemoryError::io("writing file atomically", source))
        }
    }
}

/// A sibling temporary path derived from `path`.
fn temp_beside(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "store".to_owned());
    let directory = path.parent().unwrap_or_else(|| Path::new("."));
    directory.join(format!(
        ".{name}.tmp-{}-{:x}",
        std::process::id(),
        fnv1a64(name.as_bytes())
    ))
}

/// Syncs a directory so a rename survives power loss (Unix only; a no-op elsewhere).
pub fn sync_directory(directory: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        File::open(directory)?.sync_all()
    }
    #[cfg(not(unix))]
    {
        let _ = directory;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a64_matches_reference_vectors() {
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a64(b"foobar"), 0x8594_4171_f739_67e8);
        assert_eq!(checksum_hex(0), "0000000000000000");
    }

    #[test]
    fn json_string_escapes_quotes_and_controls() {
        assert_eq!(json_string("a\"b"), "\"a\\\"b\"");
        assert_eq!(json_string("a\nb"), "\"a\\nb\"");
        assert_eq!(json_string("a\u{1}b"), "\"a\\u0001b\"");
    }
}
