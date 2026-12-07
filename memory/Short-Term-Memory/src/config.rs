use crate::{Error, Result};

/// Alternative retention models from Vol. II.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Decay {
    /// Peterson exponential temporal decay: `R(t) = exp(-lambda * t)`.
    Peterson {
        /// Decay rate per second (`s^-1`), canonical `0.10`.
        lambda: f64,
    },
    /// Independent temporal decay and intervening exposure interference:
    /// `R(t, I) = exp(-a * t - b * I)`.
    Combined {
        /// Temporal decay rate per second (`s^-1`), canonical `0.05`.
        a: f64,
        /// Interference coefficient per intervening exposure, canonical `0.08`.
        b: f64,
    },
}

impl Decay {
    /// Canonical Peterson & Peterson (1959) decay (`lambda = 0.10 s^-1`).
    pub const fn peterson() -> Self {
        Self::Peterson { lambda: 0.10 }
    }

    /// Canonical Waugh & Norman (1965) decay + interference (`a = 0.05`, `b = 0.08`).
    pub const fn combined() -> Self {
        Self::Combined { a: 0.05, b: 0.08 }
    }

    pub(crate) fn coefficients(self) -> (u32, f64, f64) {
        match self {
            Self::Peterson { lambda } => (0, lambda, 0.0),
            Self::Combined { a, b } => (1, a, b),
        }
    }

    pub(crate) fn validate(self) -> Result<()> {
        let (_, a, b) = self.coefficients();
        if !a.is_finite() || !b.is_finite() || a < 0.0 || b < 0.0 {
            return Err(Error::Config("coefficients must be finite and nonnegative"));
        }
        Ok(())
    }

    /// Temporal half-life `ln(2) / rate` in seconds (infinite if temporal rate is zero).
    pub fn half_life_secs(self) -> Result<f64> {
        self.validate()?;
        let (_, a, _) = self.coefficients();
        Ok(std::f64::consts::LN_2 / a)
    }

    /// Deterministic retention score in `[0.0, 1.0]` given elapsed nanoseconds
    /// since latest activation and intervening exposures.
    pub fn retention(self, elapsed_ns: u64, exposures: u64) -> Result<f64> {
        self.validate()?;
        let (_, a, b) = self.coefficients();
        Ok((-a * (elapsed_ns as f64 / 1e9) - b * exposures as f64).exp())
    }
}

/// Validated bounds for short-term memory.
///
/// Fields are private so construction cannot bypass capacity, payload, or model checks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub(crate) capacity: usize,
    pub(crate) max_bytes: usize,
    pub(crate) max_items: usize,
    pub(crate) decay: Decay,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            capacity: 7,
            max_bytes: 4096,
            max_items: 256,
            decay: Decay::peterson(),
        }
    }
}

impl Config {
    /// Canonical Miller (1956) seven-chunk configuration.
    pub fn miller() -> Self {
        Self::default()
    }

    /// Canonical Cowan (2001) four-chunk core focus configuration.
    pub fn core() -> Self {
        Self {
            capacity: 4,
            ..Self::default()
        }
    }

    /// Construct with explicit enforced limits (`3..=9` chunks, `4..=65536` bytes,
    /// `1..=256` raw items per chunk). Byte bound includes `u32` length prefixes.
    pub fn new(capacity: usize, max_bytes: usize, max_items: usize, decay: Decay) -> Result<Self> {
        if !(3..=9).contains(&capacity) {
            return Err(Error::Config("capacity must be 3..9"));
        }
        if !(4..=65536).contains(&max_bytes) {
            return Err(Error::Config("encoded bytes must be 4..65536"));
        }
        if !(1..=256).contains(&max_items) {
            return Err(Error::Config("raw items must be 1..256"));
        }
        decay.validate()?;
        Ok(Self {
            capacity,
            max_bytes,
            max_items,
            decay,
        })
    }

    /// Return an updated configuration using `decay` after validating its coefficients.
    pub fn with_decay(self, decay: Decay) -> Result<Self> {
        decay.validate()?;
        Ok(Self { decay, ..self })
    }

    /// Number of FIFO slots (`C`).
    pub const fn capacity(self) -> usize {
        self.capacity
    }

    /// Maximum encoded chunk bytes (`B`), including `u32` length prefixes.
    pub const fn max_bytes(self) -> usize {
        self.max_bytes
    }

    /// Maximum raw items bound into a single chunk.
    pub const fn max_items(self) -> usize {
        self.max_items
    }

    /// Active retention model.
    pub const fn decay(self) -> Decay {
        self.decay
    }

    /// Hard upper bound for resident encoded payload bytes (`C * B`).
    pub const fn payload_bound(self) -> usize {
        self.capacity * self.max_bytes
    }

    /// Effective raw-item capacity `C_eff = C * k` (Theorem 4.4) for chunk size `k`.
    pub fn effective_raw_capacity(self, items_per_chunk: usize) -> Result<usize> {
        if items_per_chunk == 0 || items_per_chunk > self.max_items {
            return Err(Error::Config(
                "items_per_chunk must be within 1..=max_items",
            ));
        }
        Ok(self.capacity * items_per_chunk)
    }
}
