use crate::{MAX_SAMPLE_BYTES, MAX_SYMBOLS, Record, TextError, TextPerception};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

const HEADER: usize = 20;
const RECORD: usize = 24;
const MAGIC: &[u8; 4] = b"SYM1";

fn corrupt(reason: &'static str) -> TextError {
    TextError::Corrupt(reason)
}

impl TextPerception {
    pub fn to_bytes(&self) -> Vec<u8> {
        self.encode(self.created_ns.unwrap_or(0))
    }

    fn encode(&self, created_ns: u64) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(self.records.len() as u32).to_le_bytes());
        out.extend_from_slice(&created_ns.to_le_bytes());
        for (id, record) in self.records.iter().enumerate() {
            out.extend_from_slice(&(id as u16).to_le_bytes());
            out.extend_from_slice(&(record.bytes.len() as u16).to_le_bytes());
            out.extend_from_slice(&record.bytes);
            out.extend_from_slice(&record.exposures.to_le_bytes());
            out.extend_from_slice(&record.first_ns.to_le_bytes());
            out.extend_from_slice(&record.last_ns.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, TextError> {
        if bytes.len() < HEADER || &bytes[..4] != MAGIC {
            return Err(corrupt("header"));
        }
        if bytes[4..6] != 1u16.to_le_bytes() || bytes[6..8] != 0u16.to_le_bytes() {
            return Err(corrupt("version or flags"));
        }
        let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        if count > MAX_SYMBOLS {
            return Err(corrupt("count"));
        }
        if bytes.len() < HEADER + count * RECORD
            || bytes.len() > HEADER + count * (RECORD + MAX_SAMPLE_BYTES)
        {
            return Err(corrupt("total length"));
        }
        // First pass validates all lengths and ids before allocating the inventory.
        let mut pos = HEADER;
        for id in 0..count {
            let header = bytes.get(pos..pos + 4).ok_or(corrupt("record header"))?;
            if u16::from_le_bytes(header[..2].try_into().unwrap()) as usize != id {
                return Err(corrupt("noncontiguous id"));
            }
            let len = u16::from_le_bytes(header[2..].try_into().unwrap()) as usize;
            if len > MAX_SAMPLE_BYTES {
                return Err(corrupt("sample length"));
            }
            pos += RECORD + len;
            if pos > bytes.len() {
                return Err(corrupt("truncated record"));
            }
            let exposures = u32::from_le_bytes(bytes[pos - 20..pos - 16].try_into().unwrap());
            if exposures == 0 {
                return Err(corrupt("zero exposures"));
            }
        }
        if pos != bytes.len() {
            return Err(corrupt("trailing bytes"));
        }
        let mut result = Self {
            records: Vec::with_capacity(count),
            mapping: HashMap::with_capacity(count),
            created_ns: Some(u64::from_le_bytes(bytes[12..20].try_into().unwrap())),
        };
        pos = HEADER;
        for id in 0..count {
            let len = u16::from_le_bytes(bytes[pos + 2..pos + 4].try_into().unwrap()) as usize;
            let sample = bytes[pos + 4..pos + 4 + len].to_vec();
            pos += 4 + len;
            if result.mapping.insert(sample.clone(), id as u16).is_some() {
                return Err(corrupt("duplicate sample"));
            }
            result.records.push(Record {
                bytes: sample,
                exposures: u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()),
                first_ns: u64::from_le_bytes(bytes[pos + 4..pos + 12].try_into().unwrap()),
                last_ns: u64::from_le_bytes(bytes[pos + 12..pos + 20].try_into().unwrap()),
            });
            pos += 20;
        }
        Ok(result)
    }

    /// Saves with a caller-supplied first-write clock; later saves preserve it.
    /// The destination's parent must already exist. Concurrent writers are rejected.
    pub fn save(&mut self, path: impl AsRef<Path>, at_ns: u64) -> Result<(), TextError> {
        let path = path.as_ref();
        let mut temp_name = path.as_os_str().to_os_string();
        temp_name.push(".tmp");
        let temp = std::path::PathBuf::from(temp_name);
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;
        let created_ns = self.created_ns.unwrap_or(at_ns);
        let result = (|| -> std::io::Result<()> {
            file.write_all(&self.encode(created_ns))?;
            file.flush()?;
            file.sync_all()?;
            fs::rename(&temp, path)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        result?;
        self.created_ns = Some(created_ns);
        Ok(())
    }

    /// Bounds file size before reading; decoding performs full structural validation.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, TextError> {
        use std::io::Read;
        let file = fs::File::open(path)?;
        let max = HEADER + MAX_SYMBOLS * (RECORD + MAX_SAMPLE_BYTES);
        let mut bytes = Vec::new();
        file.take((max + 1) as u64).read_to_end(&mut bytes)?;
        Self::from_bytes(&bytes)
    }
}
