use crate::{MAX_SYMBOLS, Perceived, Record, Signal, SymbolId, TextError, TextPerception};

impl TextPerception {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn perceive(&mut self, signal: &Signal, at_ns: u64) -> Result<Perceived, TextError> {
        let bytes = signal.as_bytes();
        if let Some(&symbol) = self.mapping.get(bytes) {
            let record = &mut self.records[usize::from(symbol)];
            record.exposures = record.exposures.saturating_add(1);
            record.last_ns = at_ns;
            return Ok(Perceived {
                symbol,
                novel: false,
                exposures: record.exposures,
            });
        }
        if self.records.len() == MAX_SYMBOLS {
            return Err(TextError::CapacityExceeded);
        }
        let symbol = self.records.len() as SymbolId;
        self.records.push(Record {
            bytes: bytes.to_vec(),
            exposures: 1,
            first_ns: at_ns,
            last_ns: at_ns,
        });
        self.mapping.insert(bytes.to_vec(), symbol);
        Ok(Perceived {
            symbol,
            novel: true,
            exposures: 1,
        })
    }

    pub fn symbol_count(&self) -> usize {
        self.records.len()
    }
    pub fn signal_of(&self, id: SymbolId) -> Option<&[u8]> {
        self.records
            .get(usize::from(id))
            .map(|record| record.bytes.as_slice())
    }
    pub fn id_of(&self, bytes: &[u8]) -> Option<SymbolId> {
        self.mapping.get(bytes).copied()
    }
}
