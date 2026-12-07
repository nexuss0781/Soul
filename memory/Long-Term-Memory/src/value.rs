use crate::{Error, Result};
use std::cmp::Ordering;
use std::hash::{Hash, Hasher};

/// Maximum opaque bytes per key.
pub const KEY_BYTES: usize = 256;
/// Maximum opaque bytes per value.
pub const VALUE_BYTES: usize = 1024;

/// Bounded, owned, opaque cue/context key. Ordering is lexicographic byte
/// order so `BTreeMap` range and prefix queries are contiguous.
#[derive(Clone, Copy, Debug)]
pub struct Key {
    pub(crate) len: u16,
    pub(crate) data: [u8; KEY_BYTES],
}
impl Default for Key {
    fn default() -> Self {
        Self {
            len: 0,
            data: [0; KEY_BYTES],
        }
    }
}
impl Key {
    /// Copy bytes after checking the fixed byte bound. Empty keys are rejected.
    pub fn new(bytes: &[u8]) -> Result<Self> {
        if bytes.is_empty() || bytes.len() > KEY_BYTES {
            return Err(Error::Invalid("key requires 1..=256 bytes"));
        }
        let mut key = Self {
            len: bytes.len() as u16,
            ..Self::default()
        };
        key.data[..bytes.len()].copy_from_slice(bytes);
        Ok(key)
    }
    /// Original bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.data[..usize::from(self.len)]
    }
}
impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.bytes() == other.bytes()
    }
}
impl Eq for Key {}
impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Key {
    fn cmp(&self, other: &Self) -> Ordering {
        self.bytes().cmp(other.bytes())
    }
}
impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.bytes().hash(state);
    }
}

/// Bounded, owned, opaque stored value (event, fact, or payload).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Value {
    pub(crate) len: u16,
    pub(crate) data: [u8; VALUE_BYTES],
}
impl Default for Value {
    fn default() -> Self {
        Self {
            len: 0,
            data: [0; VALUE_BYTES],
        }
    }
}
impl Value {
    /// Copy bytes after checking the fixed byte bound. Empty values are valid.
    pub fn new(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > VALUE_BYTES {
            return Err(Error::Invalid("value exceeds 1024 bytes"));
        }
        let mut value = Self {
            len: bytes.len() as u16,
            ..Self::default()
        };
        value.data[..bytes.len()].copy_from_slice(bytes);
        Ok(value)
    }
    /// Original bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.data[..usize::from(self.len)]
    }
}
