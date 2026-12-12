//! `MemoryManifest` — the single cross-store index (`MANIFEST.json`, memory spec §9.4).
//!
//! The manifest is human-readable JSON. It never contains episode payloads; it
//! records the store index (name, relative path, magic, version, record count,
//! byte count, checksum, required/present), the clock cursor so time resumes
//! monotonically after a restart, the lesson position, the optional trace-store
//! decision, and the relative paths of the model artifacts.
//!
//! It is rewritten atomically after every commit (temp file + fsync + rename)
//! and is the only place cross-store consistency is recorded. A tiny purpose
//! JSON writer and parser live here so no serialization dependency is added.

use std::path::Path;

use super::error::{MemoryError, MemoryResult};
use super::format::{json_string, write_atomic};

/// Sentinel stored in [`MemoryManifest::next_trial`] when a legacy manifest
/// (written before trial numbering persisted) must have its cursor derived from
/// the episodes at open time (unified design §3.4).
pub const NEXT_TRIAL_DERIVE: u64 = u64::MAX;

/// The manifest format identifier.
pub const MANIFEST_FORMAT: &str = "soul-memory-manifest-v1";
/// File name of the manifest inside the memory directory.
pub const MANIFEST_FILE: &str = "MANIFEST.json";

/// One store's manifest entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoreEntry {
    /// Logical name (`episodes`, `traces`).
    pub name: String,
    /// Path relative to the manifest's directory.
    pub path: String,
    /// File magic (`LEP1`, `LTR1`).
    pub magic: String,
    /// Format version.
    pub version: u16,
    /// Live records.
    pub records: u64,
    /// Bytes on disk, header included.
    pub bytes: u64,
    /// Lowercase hexadecimal FNV-1a 64 of the payload region.
    pub checksum: String,
    /// Whether the lesson requires this store.
    pub required: bool,
    /// Whether the store file exists.
    pub present: bool,
}

impl StoreEntry {
    /// Creates an entry for a required store.
    pub fn required(name: &str, path: &str, magic: &str, version: u16) -> Self {
        Self {
            name: name.to_owned(),
            path: path.to_owned(),
            magic: magic.to_owned(),
            version,
            records: 0,
            bytes: 0,
            checksum: "0000000000000000".to_owned(),
            required: true,
            present: false,
        }
    }

    /// Creates an entry for an optional store.
    pub fn optional(name: &str, path: &str, magic: &str, version: u16) -> Self {
        Self {
            required: false,
            ..Self::required(name, path, magic, version)
        }
    }
}

/// The cross-store index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryManifest {
    /// Format identifier; always [`MANIFEST_FORMAT`] after [`Self::new`].
    pub format: String,
    /// `true` when the file predates the provenance fields (`epoch`,
    /// `next_trial`), so a reader can report a legacy manifest instead of
    /// pretending the cursor was recorded.
    pub legacy: bool,
    /// Creation instant, nanoseconds.
    pub created_ns: u64,
    /// Last-update instant, nanoseconds.
    pub updated_ns: u64,
    /// The lesson clock cursor; time resumes from here after a restart.
    pub clock_ns: u64,
    /// The lesson clock step in nanoseconds. `0` means unspecified
    /// (legacy manifest predating this field).
    pub step_ns: u64,
    /// Current stage.
    pub stage: u8,
    /// Current trial.
    pub trial: u32,
    /// Current step.
    pub step: u32,
    /// Store index.
    pub stores: Vec<StoreEntry>,
    /// `AIWM` model factor file path, relative to the manifest's directory.
    pub model_factors: String,
    /// `ALPH1` learning-evidence file path, relative to the manifest's directory.
    pub model_evidence: String,
    /// Checkpoint generation; bumps on [`super::LessonMemory::checkpoint`].
    pub generation: u64,
    /// Open-session counter, incremented on every persistent open and persisted on
    /// commit (unified design §3.4). Every episode carries it, so records from
    /// different sessions are distinguishable.
    pub epoch: u64,
    /// The next trial number to hand out (unified design §3.4). Trial numbering
    /// continues across restarts instead of restarting at 0.
    pub next_trial: u64,
}

impl MemoryManifest {
    /// A fresh manifest for a lesson at its origin.
    pub fn new(clock_ns: u64) -> Self {
        Self {
            format: MANIFEST_FORMAT.to_owned(),
            legacy: false,
            created_ns: clock_ns,
            updated_ns: clock_ns,
            clock_ns,
            step_ns: 0,
            stage: 0,
            trial: 0,
            step: 0,
            stores: Vec::new(),
            model_factors: "../soul-model.aiwm".to_owned(),
            model_evidence: "../soul-model.alpha".to_owned(),
            generation: 0,
            epoch: 0,
            next_trial: 0,
        }
    }

    /// The entry named `name`.
    pub fn store(&self, name: &str) -> Option<&StoreEntry> {
        self.stores.iter().find(|entry| entry.name == name)
    }

    /// The entry named `name`, mutably.
    pub fn store_mut(&mut self, name: &str) -> Option<&mut StoreEntry> {
        self.stores.iter_mut().find(|entry| entry.name == name)
    }

    /// Serializes to human-readable JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(1024);
        out.push_str("{\n");
        out.push_str(&format!("  \"format\": {},\n", json_string(&self.format)));
        out.push_str(&format!("  \"created_ns\": {},\n", self.created_ns));
        out.push_str(&format!("  \"updated_ns\": {},\n", self.updated_ns));
        out.push_str(&format!("  \"clock_ns\": {},\n", self.clock_ns));
        out.push_str(&format!("  \"step_ns\": {},\n", self.step_ns));
        out.push_str(&format!("  \"stage\": {},\n", self.stage));
        out.push_str(&format!("  \"trial\": {},\n", self.trial));
        out.push_str(&format!("  \"step\": {},\n", self.step));
        out.push_str(&format!("  \"generation\": {},\n", self.generation));
        if !self.legacy {
            out.push_str(&format!("  \"epoch\": {},\n", self.epoch));
            out.push_str(&format!("  \"next_trial\": {},\n", self.next_trial));
        }
        out.push_str("  \"stores\": [\n");
        for (index, store) in self.stores.iter().enumerate() {
            out.push_str("    {\n");
            out.push_str(&format!("      \"name\": {},\n", json_string(&store.name)));
            out.push_str(&format!("      \"path\": {},\n", json_string(&store.path)));
            out.push_str(&format!(
                "      \"magic\": {},\n",
                json_string(&store.magic)
            ));
            out.push_str(&format!("      \"version\": {},\n", store.version));
            out.push_str(&format!("      \"records\": {},\n", store.records));
            out.push_str(&format!("      \"bytes\": {},\n", store.bytes));
            out.push_str(&format!(
                "      \"checksum\": {},\n",
                json_string(&store.checksum)
            ));
            out.push_str(&format!("      \"required\": {},\n", store.required));
            out.push_str(&format!("      \"present\": {}\n", store.present));
            out.push_str(if index + 1 == self.stores.len() {
                "    }\n"
            } else {
                "    },\n"
            });
        }
        out.push_str("  ],\n");
        out.push_str("  \"model\": {\n");
        out.push_str(&format!(
            "    \"factors\": {},\n",
            json_string(&self.model_factors)
        ));
        out.push_str(&format!(
            "    \"evidence\": {}\n",
            json_string(&self.model_evidence)
        ));
        out.push_str("  }\n");
        out.push_str("}\n");
        out
    }

    /// Parses manifest JSON, rejecting unknown formats and malformed numbers.
    pub fn from_json(text: &str) -> MemoryResult<Self> {
        let value = JsonParser::new(text).parse()?;
        value.as_object("manifest root")?;
        let format = value.get_string("format")?;
        if format != MANIFEST_FORMAT {
            return Err(MemoryError::corrupt(
                "manifest",
                format!("unsupported format {format:?}"),
            ));
        }
        let model_value = value
            .get("model")
            .filter(|model| model.object().is_some())
            .ok_or_else(|| MemoryError::corrupt("manifest", "missing \"model\" object"))?;
        let stores = value
            .get("stores")
            .and_then(JsonValue::array)
            .ok_or_else(|| MemoryError::corrupt("manifest", "missing \"stores\" array"))?;
        let mut entries: Vec<StoreEntry> = Vec::with_capacity(stores.len());
        for store in stores {
            store.as_object("store entry")?;
            entries.push(StoreEntry {
                name: store.get_string("name")?,
                path: store.get_string("path")?,
                magic: store.get_string("magic")?,
                version: store.get_u64("version")? as u16,
                records: store.get_u64("records")?,
                bytes: store.get_u64("bytes")?,
                checksum: store.get_string("checksum")?,
                required: store.get_bool("required")?,
                present: store.get_bool("present")?,
            });
        }
        let step_ns = match value.get("step_ns") {
            None => 0,
            Some(JsonValue::Number(value)) => *value,
            Some(_) => {
                return Err(MemoryError::corrupt("manifest", "step_ns is not a number"));
            }
        };
        let epoch = optional_u64(&value, "epoch")?;
        let next_trial = optional_u64(&value, "next_trial")?;
        Ok(Self {
            format,
            legacy: epoch.is_none() || next_trial.is_none(),
            created_ns: value.get_u64("created_ns")?,
            updated_ns: value.get_u64("updated_ns")?,
            clock_ns: value.get_u64("clock_ns")?,
            step_ns,
            stage: value.get_u64("stage")? as u8,
            trial: value.get_u64("trial")? as u32,
            step: value.get_u64("step")? as u32,
            stores: entries,
            model_factors: model_value.get_string("factors")?,
            model_evidence: model_value.get_string("evidence")?,
            generation: value.get_u64("generation")?,
            // Legacy manifests (pre-provenance) carry neither field: epoch 0 and
            // a trial cursor the opener derives from the episodes themselves
            // (design §3.4). `u64::MAX` is the documented "derive me" sentinel.
            epoch: epoch.unwrap_or(0),
            next_trial: next_trial.unwrap_or(NEXT_TRIAL_DERIVE),
        })
    }

    /// Atomically writes the manifest at `path`.
    pub fn write(&self, path: &Path) -> MemoryResult<()> {
        write_atomic(path, self.to_json().as_bytes())
    }

    /// Reads and parses the manifest at `path`; `None` when the file is absent.
    pub fn read(path: &Path) -> MemoryResult<Option<Self>> {
        match std::fs::read_to_string(path) {
            Ok(text) => Ok(Some(Self::from_json(&text)?)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(source) => Err(MemoryError::io("reading manifest", source)),
        }
    }
}

/// Reads an optional unsigned field, tolerating its absence but never its
/// malformation.
fn optional_u64(value: &JsonValue, key: &'static str) -> MemoryResult<Option<u64>> {
    match value.get(key) {
        None => Ok(None),
        Some(JsonValue::Number(number)) => Ok(Some(*number)),
        Some(_) => Err(MemoryError::corrupt(
            "manifest",
            format!("{key} is not a number"),
        )),
    }
}

/// A parsed JSON value (objects, arrays, strings, numbers, booleans, null).
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    /// `null`
    Null,
    /// `true` / `false`
    Bool(bool),
    /// A number, preserved as an unsigned integer (every manifest number is one).
    Number(u64),
    /// A string.
    String(String),
    /// An array.
    Array(Vec<JsonValue>),
    /// An object, insertion-ordered.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    fn object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            Self::Object(entries) => Some(entries),
            _ => None,
        }
    }

    fn array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    fn as_object(&self, what: &'static str) -> MemoryResult<&[(String, JsonValue)]> {
        self.object()
            .ok_or_else(|| MemoryError::corrupt("manifest", format!("{what} is not a JSON object")))
    }

    fn get(&self, key: &str) -> Option<&JsonValue> {
        self.object()?
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    }

    fn get_string(&self, key: &str) -> MemoryResult<String> {
        match self.get(key) {
            Some(Self::String(text)) => Ok(text.clone()),
            Some(_) => Err(MemoryError::corrupt(
                "manifest",
                format!("{key} is not a string"),
            )),
            None => Err(MemoryError::corrupt(
                "manifest",
                format!("missing string field {key}"),
            )),
        }
    }

    fn get_u64(&self, key: &str) -> MemoryResult<u64> {
        match self.get(key) {
            Some(Self::Number(value)) => Ok(*value),
            Some(_) => Err(MemoryError::corrupt(
                "manifest",
                format!("{key} is not a number"),
            )),
            None => Err(MemoryError::corrupt(
                "manifest",
                format!("missing number field {key}"),
            )),
        }
    }

    fn get_bool(&self, key: &str) -> MemoryResult<bool> {
        match self.get(key) {
            Some(Self::Bool(value)) => Ok(*value),
            Some(_) => Err(MemoryError::corrupt(
                "manifest",
                format!("{key} is not a boolean"),
            )),
            None => Err(MemoryError::corrupt(
                "manifest",
                format!("missing boolean field {key}"),
            )),
        }
    }
}

/// A recursive-descent parser for the JSON subset the manifest uses.
struct JsonParser<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> JsonParser<'a> {
    const fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            at: 0,
        }
    }

    fn parse(mut self) -> MemoryResult<JsonValue> {
        let value = self.value()?;
        self.whitespace();
        if self.at != self.bytes.len() {
            return Err(self.error("trailing bytes after JSON value"));
        }
        Ok(value)
    }

    fn error(&self, detail: &str) -> MemoryError {
        MemoryError::corrupt(
            "manifest",
            format!("{detail} at byte {} of MANIFEST.json", self.at),
        )
    }

    fn whitespace(&mut self) {
        while let Some(byte) = self.bytes.get(self.at) {
            if matches!(byte, b' ' | b'\t' | b'\n' | b'\r') {
                self.at += 1;
            } else {
                break;
            }
        }
    }

    fn expect(&mut self, byte: u8) -> MemoryResult<()> {
        self.whitespace();
        if self.bytes.get(self.at) == Some(&byte) {
            self.at += 1;
            Ok(())
        } else {
            Err(self.error(&format!("expected {:?}", char::from(byte))))
        }
    }

    fn value(&mut self) -> MemoryResult<JsonValue> {
        self.whitespace();
        match self.bytes.get(self.at).copied() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => self.string().map(JsonValue::String),
            Some(b't') => self.keyword("true", JsonValue::Bool(true)),
            Some(b'f') => self.keyword("false", JsonValue::Bool(false)),
            Some(b'n') => self.keyword("null", JsonValue::Null),
            Some(byte) if byte.is_ascii_digit() => self.number(),
            _ => Err(self.error("unexpected token")),
        }
    }

    fn keyword(&mut self, word: &str, value: JsonValue) -> MemoryResult<JsonValue> {
        if self.bytes[self.at..].starts_with(word.as_bytes()) {
            self.at += word.len();
            Ok(value)
        } else {
            Err(self.error(&format!("expected {word}")))
        }
    }

    fn number(&mut self) -> MemoryResult<JsonValue> {
        let start = self.at;
        while let Some(byte) = self.bytes.get(self.at) {
            if byte.is_ascii_digit() {
                self.at += 1;
            } else {
                break;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.at])
            .map_err(|_| self.error("non-UTF-8 number"))?;
        let value = text
            .parse::<u64>()
            .map_err(|_| self.error("number is not an unsigned integer"))?;
        Ok(JsonValue::Number(value))
    }

    fn string(&mut self) -> MemoryResult<String> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let Some(byte) = self.bytes.get(self.at).copied() else {
                return Err(self.error("unterminated string"));
            };
            self.at += 1;
            match byte {
                b'"' => return Ok(out),
                b'\\' => {
                    let Some(escape) = self.bytes.get(self.at).copied() else {
                        return Err(self.error("unterminated escape"));
                    };
                    self.at += 1;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'u' => {
                            let code = self.hex4()?;
                            let ch = char::from_u32(code)
                                .ok_or_else(|| self.error("invalid \\u escape"))?;
                            out.push(ch);
                        }
                        _ => return Err(self.error("invalid escape")),
                    }
                }
                byte if byte < 0x20 => return Err(self.error("control byte in string")),
                byte => {
                    // Re-decode UTF-8 by taking the raw byte and letting the
                    // string builder re-validate below.
                    let start = self.at - 1;
                    let width = utf8_width(byte);
                    let end = start + width;
                    if end > self.bytes.len() {
                        return Err(self.error("truncated UTF-8"));
                    }
                    let text = std::str::from_utf8(&self.bytes[start..end])
                        .map_err(|_| self.error("invalid UTF-8"))?;
                    out.push_str(text);
                    self.at = end;
                }
            }
        }
    }

    fn hex4(&mut self) -> MemoryResult<u32> {
        if self.at + 4 > self.bytes.len() {
            return Err(self.error("truncated \\u escape"));
        }
        let text = std::str::from_utf8(&self.bytes[self.at..self.at + 4])
            .map_err(|_| self.error("invalid \\u escape"))?;
        let value = u32::from_str_radix(text, 16).map_err(|_| self.error("invalid \\u escape"))?;
        self.at += 4;
        Ok(value)
    }

    fn array(&mut self) -> MemoryResult<JsonValue> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.whitespace();
        if self.bytes.get(self.at) == Some(&b']') {
            self.at += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.value()?);
            self.whitespace();
            match self.bytes.get(self.at) {
                Some(b',') => self.at += 1,
                Some(b']') => {
                    self.at += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(self.error("expected ',' or ']'")),
            }
        }
    }

    fn object(&mut self) -> MemoryResult<JsonValue> {
        self.expect(b'{')?;
        let mut entries = Vec::new();
        self.whitespace();
        if self.bytes.get(self.at) == Some(&b'}') {
            self.at += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            let key = self.string()?;
            self.expect(b':')?;
            let value = self.value()?;
            entries.push((key, value));
            self.whitespace();
            match self.bytes.get(self.at) {
                Some(b',') => self.at += 1,
                Some(b'}') => {
                    self.at += 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => return Err(self.error("expected ',' or '}'")),
            }
        }
    }
}

const fn utf8_width(first: u8) -> usize {
    match first {
        0x00..=0x7f => 1,
        0xc0..=0xdf => 2,
        0xe0..=0xef => 3,
        _ => 4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> MemoryManifest {
        let mut manifest = MemoryManifest::new(1_000_000_000);
        let mut episodes = StoreEntry::required("episodes", "episodes.lep", "LEP1", 1);
        episodes.records = 12;
        episodes.bytes = 4096;
        episodes.checksum = "0f1e2d3c4b5a6978".to_owned();
        episodes.present = true;
        manifest.stores.push(episodes);
        manifest
            .stores
            .push(StoreEntry::optional("traces", "traces.ltr", "LTR1", 1));
        manifest.clock_ns = 5_000_000_000;
        manifest.stage = 1;
        manifest.trial = 3;
        manifest.step = 7;
        manifest
    }

    #[test]
    fn manifest_roundtrips_through_json() {
        let manifest = sample();
        let text = manifest.to_json();
        assert!(text.contains("\"format\": \"soul-memory-manifest-v1\""));
        let parsed = MemoryManifest::from_json(&text).unwrap();
        assert_eq!(parsed, manifest);
        assert_eq!(
            parsed.store("episodes").unwrap().checksum,
            "0f1e2d3c4b5a6978"
        );
        assert!(!parsed.store("traces").unwrap().required);
        assert!(!parsed.store("traces").unwrap().present);
    }

    #[test]
    fn manifest_rejects_wrong_format() {
        let mut manifest = sample();
        manifest.format = "something-else".to_owned();
        assert!(MemoryManifest::from_json(&manifest.to_json()).is_err());
    }

    #[test]
    fn manifest_rejects_truncated_json() {
        let text = sample().to_json();
        assert!(MemoryManifest::from_json(&text[..text.len() / 2]).is_err());
    }

    #[test]
    fn json_parser_handles_strings_and_escapes() {
        let value = JsonParser::new(r#"{"a": "x\"y", "b": [1, 2], "c": true}"#)
            .parse()
            .unwrap();
        assert_eq!(value.get("a"), Some(&JsonValue::String("x\"y".to_owned())));
        assert_eq!(
            value.get("b"),
            Some(&JsonValue::Array(vec![
                JsonValue::Number(1),
                JsonValue::Number(2)
            ]))
        );
        assert_eq!(value.get("c"), Some(&JsonValue::Bool(true)));
    }

    #[test]
    fn manifest_writes_atomically() {
        let dir = std::env::temp_dir().join(format!("soul-manifest-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(MANIFEST_FILE);
        let manifest = sample();
        manifest.write(&path).unwrap();
        let read = MemoryManifest::read(&path).unwrap().unwrap();
        assert_eq!(read, manifest);
        assert!(
            MemoryManifest::read(&dir.join("absent.json"))
                .unwrap()
                .is_none()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
