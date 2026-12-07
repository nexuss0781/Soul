//! CRC-32C (Castagnoli, reflected polynomial `0x82F63B78`).
//!
//! Used to make every persisted structure self-validating. CRC-32C detects all
//! burst errors up to 32 bits and has hardware support on x86-64 (SSE4.2) and
//! AArch64. On x86-64 the hardware instruction is selected at runtime; all
//! other targets use a portable slicing-by-8 table implementation. Both paths
//! are verified against each other and against the standard check value.

const POLY: u32 = 0x82F6_3B78;

const fn make_tables() -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ POLY } else { c >> 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut i = 0;
    while i < 256 {
        let mut s = 1;
        while s < 8 {
            let prev = t[s - 1][i];
            t[s][i] = (prev >> 8) ^ t[0][(prev & 0xFF) as usize];
            s += 1;
        }
        i += 1;
    }
    t
}

static TABLES: [[u32; 256]; 8] = make_tables();

/// Portable slicing-by-8 update of the raw (pre-inverted) CRC state.
fn update_portable(mut crc: u32, data: &[u8]) -> u32 {
    let t = &TABLES;
    let (chunks, rest) = data.as_chunks::<8>();
    for c in chunks {
        let lo = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) ^ crc;
        let hi = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        crc = t[7][(lo & 0xFF) as usize]
            ^ t[6][((lo >> 8) & 0xFF) as usize]
            ^ t[5][((lo >> 16) & 0xFF) as usize]
            ^ t[4][(lo >> 24) as usize]
            ^ t[3][(hi & 0xFF) as usize]
            ^ t[2][((hi >> 8) & 0xFF) as usize]
            ^ t[1][((hi >> 16) & 0xFF) as usize]
            ^ t[0][(hi >> 24) as usize];
    }
    for &b in rest {
        crc = t[0][((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

#[cfg(target_arch = "x86_64")]
mod hw {
    use std::arch::x86_64::{_mm_crc32_u64, _mm_crc32_u8};

    /// SSE4.2 update of the raw CRC state.
    #[target_feature(enable = "sse4.2")]
    pub(super) fn update_sse42(crc: u32, data: &[u8]) -> u32 {
        let mut c64 = u64::from(crc);
        let (chunks, rest) = data.as_chunks::<8>();
        for c in chunks {
            c64 = _mm_crc32_u64(c64, u64::from_le_bytes(*c));
        }
        // The CRC state always fits in 32 bits.
        let mut crc = c64 as u32;
        for &b in rest {
            crc = _mm_crc32_u8(crc, b);
        }
        crc
    }

    #[inline]
    pub(super) fn available() -> bool {
        std::arch::is_x86_feature_detected!("sse4.2")
    }
}

#[inline]
#[allow(unsafe_code)]
fn update(crc: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if hw::available() {
            // SAFETY: the CPU supports SSE4.2, verified at runtime just above,
            // which is the only precondition of `update_sse42`.
            return unsafe { hw::update_sse42(crc, data) };
        }
    }
    update_portable(crc, data)
}

/// Computes the CRC-32C of `data`.
#[inline]
pub fn crc32c(data: &[u8]) -> u32 {
    !update(!0, data)
}

/// Incremental CRC-32C.
#[derive(Debug, Clone, Copy)]
pub struct Crc32c {
    state: u32,
}

impl Default for Crc32c {
    fn default() -> Self {
        Self::new()
    }
}

impl Crc32c {
    /// Starts a new checksum.
    #[inline]
    pub const fn new() -> Self {
        Crc32c { state: !0 }
    }

    /// Feeds bytes.
    #[inline]
    pub fn update(&mut self, data: &[u8]) {
        self.state = update(self.state, data);
    }

    /// Final checksum value.
    #[inline]
    pub const fn finish(self) -> u32 {
        !self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_check_value() {
        // RFC 3720 / iSCSI check value.
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c(b""), 0);
        // RFC 3720 B.4 test vectors.
        assert_eq!(crc32c(&[0u8; 32]), 0x8A91_36AA);
        assert_eq!(crc32c(&[0xFFu8; 32]), 0x62A8_AB43);
        let inc: Vec<u8> = (0u8..32).collect();
        assert_eq!(crc32c(&inc), 0x46DD_794E);
    }

    #[test]
    fn portable_and_dispatch_agree() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for len in 0..600usize {
            let data: Vec<u8> = (0..len)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed as u8
                })
                .collect();
            assert_eq!(!update_portable(!0, &data), crc32c(&data), "len={len}");
        }
    }

    #[test]
    fn incremental_equals_one_shot() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 31 % 251) as u8).collect();
        for split in [0, 1, 7, 8, 9, 500, 999, 1000] {
            let mut c = Crc32c::new();
            c.update(&data[..split]);
            c.update(&data[split..]);
            assert_eq!(c.finish(), crc32c(&data));
        }
    }
}
