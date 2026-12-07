use crate::{Error, Result};

/// Maximum resident records per storage subsystem and atoms per payload.
pub const CAPACITY: usize = 4;
/// Maximum opaque bytes per atom.
pub const ATOM_BYTES: usize = 256;

/// Bounded, owned, opaque symbol or feature. No heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Atom {
    pub(crate) len: u16,
    pub(crate) data: [u8; ATOM_BYTES],
}
impl Default for Atom {
    fn default() -> Self {
        Self {
            len: 0,
            data: [0; ATOM_BYTES],
        }
    }
}
impl Atom {
    /// Copy bytes after checking the fixed byte bound. Empty atoms are valid.
    pub fn new(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > ATOM_BYTES {
            return Err(Error::Invalid("atom exceeds 256 bytes"));
        }
        let mut atom = Self {
            len: bytes.len() as u16,
            ..Self::default()
        };
        atom.data[..bytes.len()].copy_from_slice(bytes);
        Ok(atom)
    }
    /// Original bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.data[..usize::from(self.len)]
    }
}

/// One to four opaque atoms, used for phonological chunks and integrated visual
/// feature bundles. Applications own feature schemas, embeddings and tokenization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Payload {
    pub(crate) count: u8,
    pub(crate) atoms: [Atom; CAPACITY],
}
impl Payload {
    /// Build a bounded chunk. Validation occurs before copying.
    pub fn new(atoms: &[Atom]) -> Result<Self> {
        if atoms.is_empty() || atoms.len() > CAPACITY {
            return Err(Error::Invalid("payload requires 1..=4 atoms"));
        }
        let mut value = Self {
            count: atoms.len() as u8,
            atoms: [Atom::default(); CAPACITY],
        };
        value.atoms[..atoms.len()].copy_from_slice(atoms);
        Ok(value)
    }
    /// Convenience constructor for one opaque atom.
    pub fn single(bytes: &[u8]) -> Result<Self> {
        Self::new(&[Atom::new(bytes)?])
    }
    /// Atoms in order.
    pub fn atoms(&self) -> &[Atom] {
        &self.atoms[..usize::from(self.count)]
    }
}
