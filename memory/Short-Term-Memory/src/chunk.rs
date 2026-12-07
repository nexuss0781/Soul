use std::iter::FusedIterator;

use crate::{Config, Error, Result};

/// Owned opaque raw items bound into one STM queue slot (Definition 2.2).
///
/// Immutable outside the store so callers cannot break framing or timestamp invariants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    pub(crate) id: u64,
    pub(crate) inserted: u64,
    pub(crate) rehearsed: u64,
    pub(crate) baseline: u64,
    pub(crate) source: u128,
    pub(crate) count: usize,
    pub(crate) data: Box<[u8]>,
}

impl Chunk {
    /// Stable nonzero identity within this store lineage.
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Opaque caller-defined provenance token (for example, upstream trace ID).
    pub const fn source(&self) -> u128 {
        self.source
    }

    /// Original insertion timestamp in nanoseconds, unaffected by rehearsal.
    pub const fn inserted_at(&self) -> u64 {
        self.inserted
    }

    /// Latest actual activation timestamp in nanoseconds (insertion or rehearsal).
    pub const fn rehearsed_at(&self) -> u64 {
        self.rehearsed
    }

    /// Store exposure count at latest activation, used to compute intervening exposures.
    pub const fn exposure_baseline(&self) -> u64 {
        self.baseline
    }

    /// Number of bound raw items (`k >= 1`).
    pub const fn raw_count(&self) -> usize {
        self.count
    }

    /// Encoded byte footprint, including 4-byte little-endian item length prefixes.
    pub fn encoded_len(&self) -> usize {
        self.data.len()
    }

    /// Raw items in original order, without copying.
    pub fn items(&self) -> Items<'_> {
        Items {
            bytes: &self.data,
            remaining: self.count,
        }
    }

    pub(crate) fn encode<B: AsRef<[u8]>>(items: &[B], cfg: Config) -> Result<Box<[u8]>> {
        if items.is_empty() || items.len() > cfg.max_items {
            return Err(Error::Chunk("raw item count out of bounds"));
        }
        let len = items.iter().try_fold(0usize, |total, item| {
            let slice = item.as_ref();
            let _ = u32::try_from(slice.len()).map_err(|_| Error::Chunk("item length overflow"))?;
            total
                .checked_add(4)
                .and_then(|n| n.checked_add(slice.len()))
                .ok_or(Error::Chunk("size overflow"))
        })?;
        if len > cfg.max_bytes {
            return Err(Error::Chunk("encoded payload too large"));
        }
        let mut data = Vec::with_capacity(len);
        for item in items {
            let slice = item.as_ref();
            data.extend_from_slice(&(slice.len() as u32).to_le_bytes());
            data.extend_from_slice(slice);
        }
        let boxed = data.into_boxed_slice();
        debug_assert!(Self::valid_encoding(&boxed, items.len()));
        Ok(boxed)
    }

    pub(crate) fn valid_encoding(data: &[u8], count: usize) -> bool {
        if count == 0 {
            return false;
        }
        let mut rest = data;
        for _ in 0..count {
            if rest.len() < 4 {
                return false;
            }
            let n = u32::from_le_bytes(rest[..4].try_into().expect("four bytes")) as usize;
            rest = &rest[4..];
            if n > rest.len() {
                return false;
            }
            rest = &rest[n..];
        }
        rest.is_empty()
    }
}

/// Borrowed iterator over validated raw item framing inside a [`Chunk`].
#[derive(Clone, Debug)]
pub struct Items<'a> {
    bytes: &'a [u8],
    remaining: usize,
}

impl<'a> Iterator for Items<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let n = u32::from_le_bytes(self.bytes[..4].try_into().expect("validated chunk")) as usize;
        let item = &self.bytes[4..4 + n];
        self.bytes = &self.bytes[4 + n..];
        self.remaining -= 1;
        Some(item)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for Items<'_> {}
impl FusedIterator for Items<'_> {}

#[cfg(test)]
mod tests {
    use super::Chunk;
    use crate::Config;

    #[test]
    fn valid_encoding_rejects_malformed_frames() {
        let cfg = Config::default();
        let ok = Chunk::encode(&[b"ab".as_slice(), b"".as_slice()], cfg).unwrap();
        assert!(Chunk::valid_encoding(&ok, 2));
        assert!(!Chunk::valid_encoding(&ok, 0));
        assert!(!Chunk::valid_encoding(&ok, 1));
        assert!(!Chunk::valid_encoding(&ok, 3));
        assert!(!Chunk::valid_encoding(&[1, 0, 0], 1));
        assert!(!Chunk::valid_encoding(&[5, 0, 0, 0, b'a'], 1));
    }
}
