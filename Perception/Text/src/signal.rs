use crate::{MAX_SAMPLE_BYTES, TextError};

/// One opaque sample, exactly as delivered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Signal {
    bytes: Vec<u8>,
}

impl Signal {
    pub fn new(bytes: Vec<u8>) -> Result<Self, TextError> {
        if bytes.len() > MAX_SAMPLE_BYTES {
            return Err(TextError::SampleTooLarge);
        }
        Ok(Self { bytes })
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signal_has_no_type() {
        // Exhaustive destructuring (without `..`) fails to compile if a field is added.
        let Signal { bytes } = Signal::new(Vec::new()).unwrap();
        assert!(bytes.is_empty());
    }
}
